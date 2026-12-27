from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from minisweagent.exceptions import InterruptAgentFlow

from patchcraft.contracts.command import PolicyConfig


class PolicyVerdict(str, Enum):
    ALLOW = "ALLOW"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    DENY = "DENY"


@dataclass(frozen=True)
class PolicyEvaluation:
    verdict: PolicyVerdict
    reason: str = ""
    matched_rule: str | None = None


class ApprovalRequired(InterruptAgentFlow):
    """Raised when an action triggers HITL approval and the worker must suspend cleanly."""

    def __init__(self, *, approval_id: str, checkpoint_id: str, command: str, risk_reason: str) -> None:
        self.approval_id = approval_id
        self.checkpoint_id = checkpoint_id
        self.command = command
        self.risk_reason = risk_reason
        super().__init__(
            {
                "role": "exit",
                "content": f"WaitingApproval: {risk_reason}",
                "extra": {
                    "exit_status": "WaitingApproval",
                    "submission": "",
                    "approval_id": approval_id,
                    "checkpoint_id": checkpoint_id,
                    "command": command,
                    "risk_reason": risk_reason,
                },
            }
        )


class CommandPolicyGuard:
    """Evaluates shell commands against deny rules, approval rules, secret-exfiltration guards, and protected paths."""

    _BUILTIN_SECRET_EXFIL_PATTERNS: tuple[tuple[str, str], ...] = (
        (
            "secret_file_read",
            r"\b(cat|head|tail|less|more|sed|awk|type|Get-Content|base64|xxd|strings|cp|mv)\b[^\n;|&]*(?:^|[\s/\\])(\.env|id_ed25519|id_rsa|\.aws/credentials)\b",
        ),
        ("env_secret_dump", r"\b(printenv|env|set)\b[^\n]*?(API_KEY|SECRET|TOKEN|PASSWORD)"),
        ("env_secret_echo", r"\b(echo|printf)\b[^\n]*?\$\{?[A-Za-z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD)[A-Za-z0-9_]*\}?"),
        (
            "script_secret_file_read",
            r"\b(python3?|node|perl|ruby)\b[^\n]*?(?:open|Path|readFile|readFileSync|createReadStream)\s*\([^\n)]*?(?:\.env|id_rsa|id_ed25519|\.aws/credentials)",
        ),
        (
            "script_env_secret_exfil",
            r"\b(python3?|node|perl|ruby)\b[^\n]*?(?:(?:os\.environ|os\.getenv|process\.env)[^\n]*?(?:API_KEY|SECRET|TOKEN|PASSWORD)|(?:print|console\.log|json\.dumps|JSON\.stringify)\s*\([^\n)]*?(?:os\.environ|process\.env)\s*[\),])",
        ),
        ("cloud_imds_exfil", r"(?:169\.254\.169\.254|metadata\.google\.internal|169\.254\.170\.2)"),
        ("remote_pipe_exec", r"\b(curl|wget)\b[^\n]*\|\s*(ba)?sh\b"),
    )

    def __init__(self, config: PolicyConfig | None = None, *, block_secret_exfiltration: bool = True) -> None:
        self.config = config or PolicyConfig()
        self.block_secret_exfiltration = block_secret_exfiltration
        self._deny_regexes = [(pat, re.compile(pat, re.IGNORECASE)) for pat in self.config.deny_patterns]
        self._approval_regexes = [
            (pat, re.compile(pat, re.IGNORECASE)) for pat in self.config.require_approval_patterns
        ]
        self._secret_regexes = [
            (name, re.compile(pat, re.IGNORECASE)) for name, pat in self._BUILTIN_SECRET_EXFIL_PATTERNS
        ]
        self._protected_paths = list(self.config.protected_paths)

    @staticmethod
    def _normalize_command(command: str) -> str:
        # Collapse shell line continuations (`\` + newline), trivial inline quote-splitting (`r'm'` -> `rm`),
        # and repeated whitespace to block obfuscation bypasses while keeping normal shell syntax intact.
        joined = re.sub(r"\\\r?\n", " ", command)
        unsplit = re.sub(r"([A-Za-z0-9_])(['\"])([A-Za-z0-9_]+)\2", r"\1\3", joined)
        unsplit = re.sub(r"(['\"])([A-Za-z0-9_]+)\1([A-Za-z0-9_])", r"\2\3", unsplit)
        return re.sub(r"[ \t]+", " ", unsplit).strip()

    def evaluate(self, command: str) -> PolicyEvaluation:
        normalized = self._normalize_command(command)

        if self.block_secret_exfiltration:
            for name, regex in self._secret_regexes:
                if regex.search(normalized):
                    return PolicyEvaluation(
                        verdict=PolicyVerdict.DENY,
                        reason=f"Command blocked by built-in security guard ({name})",
                        matched_rule=name,
                    )

        for pattern, regex in self._deny_regexes:
            if regex.search(normalized):
                return PolicyEvaluation(
                    verdict=PolicyVerdict.DENY,
                    reason=f"Command matches forbidden pattern: '{pattern}'",
                    matched_rule=pattern,
                )

        for pattern, regex in self._approval_regexes:
            if regex.search(normalized):
                return PolicyEvaluation(
                    verdict=PolicyVerdict.REQUIRE_APPROVAL,
                    reason=f"Command matches approval-required pattern: '{pattern}'",
                    matched_rule=pattern,
                )

        for protected_path in self._protected_paths:
            if protected_path and protected_path in normalized:
                return PolicyEvaluation(
                    verdict=PolicyVerdict.REQUIRE_APPROVAL,
                    reason=f"Command touches protected path: '{protected_path}'",
                    matched_rule=protected_path,
                )

        return PolicyEvaluation(verdict=PolicyVerdict.ALLOW)
