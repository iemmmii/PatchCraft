from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EventType(str, Enum):
    TASK_STARTED = "TASK_STARTED"
    THOUGHT = "THOUGHT"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    OUTPUT_EXTERNALIZED = "OUTPUT_EXTERNALIZED"
    CONTEXT_COMPACTED = "CONTEXT_COMPACTED"
    DOOM_LOOP_DETECTED = "DOOM_LOOP_DETECTED"
    SUBAGENT_STARTED = "SUBAGENT_STARTED"
    SUBAGENT_FINISHED = "SUBAGENT_FINISHED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    CHECKPOINT_SAVED = "CHECKPOINT_SAVED"
    METRIC_UPDATE = "METRIC_UPDATE"
    TASK_FINISHED = "TASK_FINISHED"
    TASK_FAILED = "TASK_FAILED"


class AgentEvent(BaseModel):
    """Immutable, strictly ordered execution event matching contracts/agent_event.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    task_id: str = Field(min_length=1)
    seq_id: int = Field(ge=1)
    step_count: int = Field(default=0, ge=0)
    event_type: EventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    trace_id: str | None = None
    execution_epoch: int | None = Field(default=None, ge=0)
    worker_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
