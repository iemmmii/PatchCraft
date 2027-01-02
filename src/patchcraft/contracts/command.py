from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CommandType(str, Enum):
    START = "START"
    RESUME = "RESUME"
    CANCEL = "CANCEL"
    VERIFY = "VERIFY"


class VerificationMode(str, Enum):
    OPTIONAL = "OPTIONAL"
    STRICT_TESTS = "STRICT_TESTS"


class VerificationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: VerificationMode = VerificationMode.OPTIONAL
    verify_command: str | None = None
    regression_command: str | None = None


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_id: str = Field(min_length=1)
    approved: bool
    modified_command: str | None = None
    comment: str | None = None
    reviewer_id: str | None = None


class LlmConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key: str | None = None
    primary_model: str
    fast_model: str | None = None


class LimitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(default=40, ge=1)
    max_total_tokens: int = Field(default=120_000, ge=1000)
    max_cost_usd: float = Field(default=3.0, ge=0.0)
    command_timeout_sec: int = Field(default=60, ge=1)


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    require_approval_patterns: list[str] = Field(default_factory=list)
    protected_paths: list[str] = Field(default_factory=list)
    deny_patterns: list[str] = Field(default_factory=list)


class TaskCommand(BaseModel):
    """Command dispatched from craft-runtime (Java) matching contracts/task_command.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    command_type: CommandType
    command_id: str | None = None
    task_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    issued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    container_id: str | None = None
    repo_path: str = "/workspace"
    base_commit: str | None = None
    verification: VerificationConfig | None = None
    revision_id: str | None = None
    verification_run_id: str | None = None
    target_patch_sha256: str | None = None
    origin_task_id: str | None = None
    origin_review_id: str | None = None
    parent_revision_id: str | None = None
    problem_statement: str | None = None
    checkpoint_ref: str | None = None
    approval_decision: ApprovalDecision | None = None
    llm_config: LlmConfig | None = None
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
