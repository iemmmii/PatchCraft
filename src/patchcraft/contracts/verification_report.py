"""Pydantic v2 contract for structured verification reports (`contracts/verification_report.schema.json`, Wave 2.0 F31)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OutcomeCategory = Literal[
    "VERIFIED_FIX",
    "ALREADY_RESOLVED",
    "BASELINE_ALREADY_PASSING",
    "ENV_ERROR",
    "TARGET_TEST_FAILED",
    "REGRESSION_FAILED",
    "APPLY_FAILED",
    "NO_CHANGES",
    "COMMAND_REJECTED",
]

IsolationMode = Literal["git_worktree_local", "docker_container", "disabled"]


class VerificationReportPayload(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    task_id: str | None = None
    revision_id: str | None = None
    verification_run_id: str | None = None
    base_commit: str
    patch_sha256: str | None = None
    verified: bool
    already_resolved: bool = False
    baseline_reproduced: bool = False
    outcome_category: OutcomeCategory
    repair_verdict: str | None = None
    verify_command: str | None = None
    regression_command: str | None = None
    pre_test_exit_code: int | None = None
    post_test_exit_code: int | None = None
    regression_exit_code: int | None = None
    isolation_mode: IsolationMode = "git_worktree_local"
    environment: str | None = None
    verifier_version: str = "1.1"
    error: str = ""
