from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

_DIFF_HDR_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+?)(?:\t.*)?$")
_HUNK_LINE_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@")
_DEBUG_PRINT_PATTERNS: tuple[tuple[str, re.Pattern[str], set[str]], ...] = (
    ("DEBUG_PRINT_PY", re.compile(r"^\s*print\s*\("), {".py"}),
    ("DEBUG_BREAKPOINT", re.compile(r"\b(?:breakpoint\s*\(|pdb\.set_trace|debugger\s*;)"), {".py", ".ts", ".tsx", ".js"}),
    ("DEBUG_CONSOLE_LOG", re.compile(r"\bconsole\.(?:log|debug)\s*\("), {".ts", ".tsx", ".js"}),
    ("DEBUG_SYSOUT", re.compile(r"\bSystem\.out\.print(?:ln)?\s*\("), {".java"}),
    ("TODO_FIXME_ADDED", re.compile(r"\b(?:TODO|FIXME|XXX|HACK)\b"), {".py", ".java", ".ts", ".tsx", ".go"}),
)


class HygieneIssue(BaseModel):
    file_path: str
    line: int
    rule: str
    severity: str = "WARN"
    snippet: str
    message: str


class PatchHygieneReport(BaseModel):
    files_checked: int = 0
    added_lines: int = 0
    error_count: int = 0
    warning_count: int = 0
    clean: bool = True
    issues: list[HygieneIssue] = Field(default_factory=list)

    def format_text(self) -> str:
        verdict = "CLEAN" if self.clean else f"ISSUES (errors={self.error_count}, warnings={self.warning_count})"
        lines = [
            f"[PATCH HYGIENE CHECK: {verdict}] (files={self.files_checked}, added_lines={self.added_lines})"
        ]
        for iss in self.issues[:20]:
            lines.append(f"  - [{iss.severity}] {iss.file_path}:{iss.line} ({iss.rule}) {iss.message}")
        if not self.issues:
            lines.append("  Zero hygiene issues found in added diff lines.")
        return "\n".join(lines)

    def render_markdown(self) -> str:
        verdict = "PASS" if self.clean else "FAIL"
        lines = [
            f"## PatchCraft Diff Hygiene Audit — **{verdict}**",
            f"- **Files**: `{self.files_checked}` | **Added Lines**: `{self.added_lines}` | **Errors**: `{self.error_count}` | **Warnings**: `{self.warning_count}`",
        ]
        if self.issues:
            lines.extend(["", "| File | Line | Rule | Severity | Message |", "| :--- | :---: | :--- | :---: | :--- |"])
            for iss in self.issues[:30]:
                lines.append(f"| `{iss.file_path}` | `{iss.line}` | `{iss.rule}` | `{iss.severity}` | {iss.message} |")
        return "\n".join(lines)


class PatchHygieneChecker:
    """Scans ONLY added (`+`) lines of a unified diff for PR-hygiene defects:
    leftover debug prints/breakpoints, tab-indented Python, trailing whitespace, and conflict markers."""

    def scan_diff(self, diff_text: str, *, strict_warnings: bool = False) -> PatchHygieneReport:
        issues: list[HygieneIssue] = []
        current_file: str | None = None
        cur_line = 0
        files_seen: set[str] = set()
        added_count = 0

        for raw in diff_text.splitlines():
            if raw.startswith("+++ "):
                m = _DIFF_HDR_RE.match(raw)
                if m:
                    f = m.group(1).strip()
                    current_file = None if f == "/dev/null" else f.lstrip("./")
                    if current_file:
                        files_seen.add(current_file)
                continue
            if raw.startswith("@@ "):
                hm = _HUNK_LINE_RE.match(raw)
                if hm:
                    cur_line = int(hm.group(1))
                continue
            if current_file is None:
                continue
            if raw.startswith("+") and not raw.startswith("+++"):
                content = raw[1:]
                added_count += 1
                ext = Path(current_file).suffix.lower()
                is_test = (
                    "/tests/" in current_file.lower()
                    or current_file.lower().startswith("tests/")
                    or Path(current_file).name.lower().startswith("test_")
                )
                if re.match(r"^(?:<{7}|={7}|>{7})", content):
                    issues.append(
                        HygieneIssue(
                            file_path=current_file,
                            line=cur_line,
                            rule="MERGE_CONFLICT_MARKER",
                            severity="ERROR",
                            snippet=content[:80],
                            message="Unresolved Git merge conflict marker in added line",
                        )
                    )
                if ext == ".py" and content.startswith("\t"):
                    issues.append(
                        HygieneIssue(
                            file_path=current_file,
                            line=cur_line,
                            rule="PYTHON_TAB_INDENT",
                            severity="ERROR",
                            snippet=content[:80],
                            message="Tab indentation added in Python file (violates PEP 8 spaces)",
                        )
                    )
                if content.endswith((" ", "\t")) and content.strip():
                    issues.append(
                        HygieneIssue(
                            file_path=current_file,
                            line=cur_line,
                            rule="TRAILING_WHITESPACE",
                            severity="WARN",
                            snippet=content[:80],
                            message="Trailing whitespace on added line",
                        )
                    )
                for rule_name, pat, exts in _DEBUG_PRINT_PATTERNS:
                    if ext not in exts:
                        continue
                    if rule_name == "DEBUG_PRINT_PY" and (is_test or "/cli/" in current_file.lower()):
                        continue
                    if pat.search(content):
                        sev = "ERROR" if rule_name == "DEBUG_BREAKPOINT" else "WARN"
                        issues.append(
                            HygieneIssue(
                                file_path=current_file,
                                line=cur_line,
                                rule=rule_name,
                                severity=sev,
                                snippet=content.strip()[:80],
                                message=f"Detected {rule_name.lower().replace('_', ' ')} in added production code",
                            )
                        )
                cur_line += 1
            elif not raw.startswith("-"):
                cur_line += 1

        err_cnt = sum(1 for i in issues if i.severity == "ERROR")
        warn_cnt = sum(1 for i in issues if i.severity == "WARN")
        clean = (err_cnt == 0) and (not strict_warnings or warn_cnt == 0)
        return PatchHygieneReport(
            files_checked=len(files_seen),
            added_lines=added_count,
            error_count=err_cnt,
            warning_count=warn_cnt,
            clean=clean,
            issues=issues,
        )

    def check_working_tree(self, repo_root: Path | str, *, base_ref: str = "HEAD", strict_warnings: bool = False) -> PatchHygieneReport:
        root = Path(repo_root).resolve()
        if not (root / ".git").exists():
            return PatchHygieneReport()
        proc = subprocess.run(
            ["git", "diff", base_ref],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return PatchHygieneReport()
        return self.scan_diff(proc.stdout, strict_warnings=strict_warnings)
