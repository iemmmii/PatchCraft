from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_HUNK_LINE_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class FindingSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class SecurityFinding(BaseModel):
    severity: FindingSeverity
    rule_id: str
    file_path: str
    line: int
    message: str
    snippet: str = ""


class PatchSecurityReport(BaseModel):
    clean: bool
    findings: list[SecurityFinding] = Field(default_factory=list)

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == FindingSeverity.CRITICAL)

    @property
    def high_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == FindingSeverity.HIGH)

    def format_text(self) -> str:
        if self.clean:
            return "[PATCH SECURITY SCAN] CLEAN (0 findings)."
        lines = [
            f"[PATCH SECURITY SCAN] {len(self.findings)} finding(s) "
            f"(CRITICAL={self.critical_count}, HIGH={self.high_count}):"
        ]
        for f in self.findings:
            lines.append(f"- [{f.severity.value}] {f.rule_id} at {f.file_path}:{f.line}: {f.message}")
        return "\n".join(lines)


@dataclass(frozen=True)
class _SecurityRule:
    rule_id: str
    severity: FindingSeverity
    pattern: re.Pattern[str]
    message: str


_DEFAULT_RULES: tuple[_SecurityRule, ...] = (
    _SecurityRule(
        rule_id="SECRET_PRIVATE_KEY",
        severity=FindingSeverity.CRITICAL,
        pattern=re.compile(r"-----BEGIN\s+(?:RSA|EC|OPENSSH|DSA|PGP)?\s*PRIVATE KEY-----"),
        message="Private key material detected in added diff lines.",
    ),
    _SecurityRule(
        rule_id="SECRET_API_KEY",
        severity=FindingSeverity.CRITICAL,
        pattern=re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
        message="Hardcoded API token or cloud access key detected in added diff lines.",
    ),
    _SecurityRule(
        rule_id="SECRET_HARDCODED_PASSWORD",
        severity=FindingSeverity.CRITICAL,
        pattern=re.compile(
            r"(?i)\b(?:api_key|secret_key|password|passwd|access_token)\s*[:=]\s*['\"][A-Za-z0-9_/+=-]{12,}['\"]"
        ),
        message="Potential hardcoded credential literal added in patch.",
    ),
    _SecurityRule(
        rule_id="PY_CODE_EXECUTION",
        severity=FindingSeverity.HIGH,
        pattern=re.compile(r"(?<![.\w])(?:eval|exec)\s*\("),
        message="Dynamic code execution sink (`eval`/`exec`) introduced.",
    ),
    _SecurityRule(
        rule_id="PY_UNSAFE_DESERIALIZE",
        severity=FindingSeverity.HIGH,
        pattern=re.compile(r"\bpickle\.loads?\s*\(|\byaml\.load\s*\((?![^)]*Loader\s*=\s*(?:yaml\.)?SafeLoader)"),
        message="Unsafe deserialization (`pickle.load` or `yaml.load` without SafeLoader) introduced.",
    ),
    _SecurityRule(
        rule_id="SHELL_INJECTION_SINK",
        severity=FindingSeverity.HIGH,
        pattern=re.compile(r"subprocess\.\w+\([^)]*shell\s*=\s*True|Runtime\.getRuntime\(\)\.exec\s*\("),
        message="Shell command execution sink (`shell=True` or `Runtime.getRuntime().exec`) introduced.",
    ),
    _SecurityRule(
        rule_id="DEBUG_BREAKPOINT",
        severity=FindingSeverity.LOW,
        pattern=re.compile(r"\b(?:breakpoint\(\)|pdb\.set_trace\(\))"),
        message="Interactive debugger breakpoint left in added code.",
    ),
)


class PatchSecurityScanner:
    """Scans ONLY added (`+`) lines of a unified git diff for leaked secrets, injection sinks, and debug leftovers."""

    def __init__(self, rules: tuple[_SecurityRule, ...] = _DEFAULT_RULES) -> None:
        self.rules = rules

    def scan_diff(self, patch_text: str) -> PatchSecurityReport:
        findings: list[SecurityFinding] = []
        current_file = "<unknown>"
        curr_line = 0

        for raw_line in patch_text.splitlines():
            fm = _DIFF_FILE_RE.match(raw_line)
            if fm:
                current_file = fm.group(2).strip()
                curr_line = 0
                continue
            hm = _HUNK_LINE_RE.match(raw_line)
            if hm:
                curr_line = int(hm.group(1))
                continue
            if raw_line.startswith("+++ ") or raw_line.startswith("--- "):
                continue
            if raw_line.startswith("+"):
                added_content = raw_line[1:]
                stripped = added_content.strip()
                is_comment = stripped.startswith("#") or stripped.startswith("//") or stripped.startswith("*")
                for rule in self.rules:
                    is_secret_rule = rule.rule_id.startswith("SECRET_")
                    if is_comment and not is_secret_rule:
                        continue
                    if rule.pattern.search(added_content):
                        findings.append(
                            SecurityFinding(
                                severity=rule.severity,
                                rule_id=rule.rule_id,
                                file_path=current_file,
                                line=max(1, curr_line),
                                message=rule.message,
                                snippet="[REDACTED SECRET]" if is_secret_rule else stripped[:120],
                            )
                        )
                curr_line += 1
            elif raw_line.startswith(" "):
                curr_line += 1

        return PatchSecurityReport(clean=len(findings) == 0, findings=findings)
