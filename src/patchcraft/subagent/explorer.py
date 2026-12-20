from __future__ import annotations

import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from pydantic import BaseModel, Field

from minisweagent import Environment, Model
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import Submitted

from patchcraft.context.externalizer import ExternalizerConfig, OutputExternalizer
from patchcraft.contracts.command import PolicyConfig
from patchcraft.policy.guard import CommandPolicyGuard, PolicyEvaluation, PolicyVerdict

DEFAULT_MUTATING_DENY_PATTERNS: list[str] = [
    r"(?:^|[;&|]\s*)(?:rm|mv|cp|mkdir|rmdir|touch|chmod|chown|chgrp|ln|dd|truncate|install)\b",
    r"(?:^|[;&|]\s*)git\s+(?:add|commit|push|pull|merge|rebase|reset|checkout|switch|clean|cherry-pick|apply|stash|tag)\b",
    r"(?:^|[;&|]\s*)sed\s+.*-i\b",
    r"(?:^|[;&|]\s*)(?:tee|patch)\b",
    r"(?:^|[;&|]\s*)(?:pip|pip3|uv|npm|pnpm|yarn|apt|apt-get|yum|brew)\s+(?:install|uninstall|remove|add)\b",
    r"(?:^|[;&|]\s*)(?:mvn|gradle|\./mvnw|\./gradlew)\s+.*(?:deploy|install|clean)\b",
    r"(?:^|[^0-9])>{1,2}\s*[^&]",  # shell file redirection > or >> (excluding 2>&1)
]

EXPLORER_SYSTEM_TEMPLATE = """\
You are a read-only Codebase Exploration Subagent for PatchCraft.
Your ONLY job is to investigate the repository quickly and return a crisp, verified technical report to the parent agent.
STRICT RULES:
1. You have READ-ONLY access. NEVER modify files, write files, or run mutating git commands.
2. Focus on locating exact file paths, line numbers, class/method definitions, callers, and root-cause evidence.
3. When you have enough verified evidence, immediately finish by running:
   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
   followed by a concise structured report with:
   - Relevant Files & Line Ranges
   - Key Symbols & Call Flow
   - Root Cause Evidence / Findings
   - Recommended Focus for Parent Agent\
"""

EXPLORER_INSTANCE_TEMPLATE = """\
Exploration query from parent agent:
<query>
{{ task }}
</query>
Investigate using read-only commands (grep, find, sed -n, git log, git blame) and submit a concise structured report.\
"""


class ReadOnlyEnvironmentWrapper:
    """Wraps any Environment to strictly enforce read-only commands and compact oversized outputs."""

    def __init__(
        self,
        inner_env: Environment,
        *,
        extra_deny_patterns: list[str] | None = None,
        externalizer_config: ExternalizerConfig | None = None,
    ) -> None:
        self._inner = inner_env
        self.config = getattr(inner_env, "config", {})
        deny_patterns = list(DEFAULT_MUTATING_DENY_PATTERNS) + list(extra_deny_patterns or [])
        self._guard = CommandPolicyGuard(PolicyConfig(deny_patterns=deny_patterns))
        self._externalizer = OutputExternalizer(
            externalizer_config or ExternalizerConfig(max_chars=3000, max_lines=90, head_lines=25, tail_lines=25)
        )
        self.commands_executed: list[str] = []
        self.blocked_commands: list[str] = []
        self._step = 0

    def evaluate_command(self, command: str) -> PolicyEvaluation:
        stripped = command.strip()
        # Allow pure submission markers without opening a shell-chaining bypass (e.g. `echo COMPLETE_...; rm -rf /`)
        lines = stripped.splitlines()
        if lines and re.fullmatch(r"echo\s+['\"]?COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT['\"]?", lines[0].strip()):
            if len(lines) == 1:
                return PolicyEvaluation(verdict=PolicyVerdict.ALLOW)
            trailing = "\n".join(lines[1:])
            # Sanitize harmless prose arrows (`->`) while still blocking mutating commands or redirections
            sanitized_trailing = trailing.replace("->", " to ")
            return self._guard.evaluate(sanitized_trailing)
        return self._guard.evaluate(command)

    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
        command = str(action.get("command", ""))
        self._step += 1
        evaluation = self.evaluate_command(command)
        if evaluation.verdict != PolicyVerdict.ALLOW:
            self.blocked_commands.append(command)
            return {
                "output": (
                    f"[READ-ONLY SUBAGENT BLOCKED] {evaluation.reason}. "
                    "Only read-only inspection commands are allowed in exploration subagents."
                ),
                "returncode": 126,
                "exception_info": "ReadOnlyPolicyViolation",
            }
        self.commands_executed.append(command)
        raw_out = self._inner.execute(action, cwd=cwd) if cwd else self._inner.execute(action)
        compacted, _ = self._externalizer.externalize(raw_out, step_count=self._step)
        return compacted

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return self._inner.get_template_vars(**kwargs)

    def serialize(self) -> dict[str, Any]:
        return {
            "info": {
                "config": {
                    "environment_type": "patchcraft.subagent.ReadOnlyEnvironmentWrapper",
                    "commands_executed": len(self.commands_executed),
                    "blocked_commands": len(self.blocked_commands),
                }
            }
        }


class ExplorationSubagentConfig(BaseModel):
    step_limit: int = Field(default=8, ge=1)
    cost_limit: float = Field(default=0.30, ge=0.0)
    system_template: str = EXPLORER_SYSTEM_TEMPLATE
    instance_template: str = EXPLORER_INSTANCE_TEMPLATE
    extra_deny_patterns: list[str] = Field(default_factory=list)


class ExplorationReport(BaseModel):
    """Compact structured finding returned from an isolated subagent back to the parent agent."""

    subagent_id: str
    query: str
    summary: str
    exit_status: str
    steps_used: int = 0
    cost_usd: float = 0.0
    commands_executed: list[str] = Field(default_factory=list)
    blocked_commands: list[str] = Field(default_factory=list)

    def to_observation_text(self) -> str:
        return (
            f"[SUBAGENT EXPLORATION REPORT: id={self.subagent_id} | status={self.exit_status} | "
            f"steps={self.steps_used} | cost=${self.cost_usd:.4f}]\n"
            f"Query: {self.query}\n"
            f"Findings:\n{self.summary}"
        )


class ExplorationSubagentRunner:
    """Spawns isolated read-only subagents so noisy codebase exploration never pollutes parent context."""

    def __init__(
        self,
        *,
        model: Model,
        env: Environment,
        config: ExplorationSubagentConfig | None = None,
    ) -> None:
        self.model = model
        self.env = env
        self.config = config or ExplorationSubagentConfig()

    def explore(self, query: str) -> ExplorationReport:
        subagent_id = f"sub_{uuid.uuid4().hex[:8]}"
        ro_env = ReadOnlyEnvironmentWrapper(
            self.env,
            extra_deny_patterns=self.config.extra_deny_patterns,
        )
        worker = DefaultAgent(
            model=self.model,
            env=ro_env,
            system_template=self.config.system_template,
            instance_template=self.config.instance_template,
            step_limit=self.config.step_limit,
            cost_limit=self.config.cost_limit,
            context={"context_class": "full"},
        )

        try:
            exit_extra = worker.run(query)
        except Submitted as exc:
            exit_extra = dict(exc.messages[-1].get("extra", {}))

        exit_status = str(exit_extra.get("exit_status", "Unknown"))
        summary = str(exit_extra.get("submission", "")).strip()
        if not summary:
            # Fallback to the latest non-empty assistant content if step limit was hit before explicit submit
            for msg in reversed(worker.messages):
                if msg.get("role") == "assistant" and (msg.get("content") or "").strip():
                    summary = str(msg["content"]).strip()
                    break
            if not summary:
                summary = f"Subagent ended with status '{exit_status}' without a textual summary."

        return ExplorationReport(
            subagent_id=subagent_id,
            query=query,
            summary=summary,
            exit_status=exit_status,
            steps_used=worker.n_calls,
            cost_usd=float(worker.cost),
            commands_executed=list(ro_env.commands_executed),
            blocked_commands=list(ro_env.blocked_commands),
        )

    def explore_parallel(self, queries: list[str], *, max_workers: int = 3) -> list[ExplorationReport]:
        """Run multiple independent read-only explorations concurrently and return reports in input order."""
        if not queries:
            return []
        if len(queries) == 1 or max_workers <= 1:
            return [self.explore(q) for q in queries]

        results: dict[int, ExplorationReport] = {}
        with ThreadPoolExecutor(max_workers=min(max_workers, len(queries))) as pool:
            future_to_idx = {pool.submit(self.explore, q): idx for idx, q in enumerate(queries)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
        return [results[i] for i in range(len(queries))]


def parse_explore_command(command: str) -> str | None:
    """Detect virtual CLI delegation command `patchcraft-explore <query>`."""
    match = re.match(r"^\s*patchcraft-explore\s+(.+?)\s*$", command, re.DOTALL)
    if not match:
        return None
    raw = match.group(1).strip()
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        return raw[1:-1].strip()
    return raw
