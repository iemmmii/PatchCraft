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
    """Evaluates shell commands against deny rules, approval rules, and protected paths."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()
        self._deny_regexes = [(pat, re.compile(pat, re.IGNORECASE)) for pat in self.config.deny_patterns]
        self._approval_regexes = [
            (pat, re.compile(pat, re.IGNORECASE)) for pat in self.config.require_approval_patterns
        ]
        self._protected_paths = list(self.config.protected_paths)

    def evaluate(self, command: str) -> PolicyEvaluation:
        for pattern, regex in self._deny_regexes:
            if regex.search(command):
                return PolicyEvaluation(
                    verdict=PolicyVerdict.DENY,
                    reason=f"Command matches forbidden pattern: '{pattern}'",
                    matched_rule=pattern,
                )

        for pattern, regex in self._approval_regexes:
            if regex.search(command):
                return PolicyEvaluation(
                    verdict=PolicyVerdict.REQUIRE_APPROVAL,
                    reason=f"Command matches approval-required pattern: '{pattern}'",
                    matched_rule=pattern,
                )

        for protected_path in self._protected_paths:
            if protected_path and protected_path in command:
                return PolicyEvaluation(
                    verdict=PolicyVerdict.REQUIRE_APPROVAL,
                    reason=f"Command touches protected path: '{protected_path}'",
                    matched_rule=protected_path,
                )

        return PolicyEvaluation(verdict=PolicyVerdict.ALLOW)
