from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskStatus(str, Enum):
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class TodoStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    BLOCKED = "blocked"


class TodoItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    content: str
    status: TodoStatus = TodoStatus.PENDING


class ExternalizedOutputRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(min_length=1)
    path_in_sandbox: str
    total_lines: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    summary: str


class PendingApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_id: str = Field(min_length=1)
    tool_name: str
    command: str
    risk_reason: str
    raw_action: dict[str, Any] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    compaction_count: int = Field(default=0, ge=0)
    doom_loop_triggers: int = Field(default=0, ge=0)


class CheckpointState(BaseModel):
    """Pure JSON-serializable snapshot matching contracts/checkpoint_state.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    task_id: str = Field(min_length=1)
    checkpoint_id: str = Field(min_length=1)
    parent_checkpoint_id: str | None = None
    base_commit: str | None = None
    step_count: int = Field(default=0, ge=0)
    seq_id: int = Field(default=0, ge=0)
    status: TaskStatus = TaskStatus.RUNNING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    messages: list[dict[str, Any]] = Field(default_factory=list)
    todo_items: list[TodoItem] = Field(default_factory=list)
    externalized_outputs: dict[str, ExternalizedOutputRef] = Field(default_factory=dict)
    recent_error_signatures: list[str] = Field(default_factory=list)
    context_state: dict[str, Any] = Field(default_factory=dict)
    pending_approval: PendingApproval | None = None
    metrics: RunMetrics = Field(default_factory=RunMetrics)
