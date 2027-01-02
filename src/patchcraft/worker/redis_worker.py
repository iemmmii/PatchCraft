from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.checkpoint.http_store import HttpCheckpointStore
from patchcraft.checkpoint.store import CheckpointStore, LocalFileCheckpointStore
from patchcraft.contracts.command import CommandType, TaskCommand, VerificationMode
from patchcraft.contracts.events import EventType
from patchcraft.environments.attachable_docker import AttachableDockerEnvironment
from patchcraft.environments.patch_export import (
    PatchExportResult,
    capture_base_commit,
    export_git_patch,
    verify_commit_exists,
)
from patchcraft.sinks.base import CompositeEventSink, EventSink, NullEventSink
from patchcraft.sinks.jsonl import JsonlEventSink
from patchcraft.sinks.redis_stream import RedisStreamEventSink
from patchcraft.worker.verifier_hook import run_default_patch_verification

logger = logging.getLogger("patchcraft.worker")

# Atomic Redis Lua scripts eliminating TOCTOU race between XPENDING ownership check and XCLAIM/XACK (P0-3 / F15).
_LUA_OWNED_RENEW = """
local pending = redis.call('XPENDING', KEYS[1], ARGV[1], ARGV[3], ARGV[3], 1)
if not pending or #pending == 0 then
    return 0
end
if pending[1][2] ~= ARGV[2] then
    return 0
end
redis.call('XCLAIM', KEYS[1], ARGV[1], ARGV[2], 0, ARGV[3], 'JUSTID')
return 1
"""

_LUA_OWNED_ACK = """
local pending = redis.call('XPENDING', KEYS[1], ARGV[1], ARGV[3], ARGV[3], 1)
if not pending or #pending == 0 then
    return 0
end
if pending[1][2] ~= ARGV[2] then
    return 0
end
return redis.call('XACK', KEYS[1], ARGV[1], ARGV[3])
"""

DEFAULT_CLOUD_SYSTEM_TEMPLATE = """\
You are PatchCraft, an autonomous software engineering agent managed by CraftRuntime.
Built-in virtual commands (emit as a standalone single-line command inside your bash block without `cd` or chaining):
- View file lines: `patchcraft-view {"path": "relative/path.java", "start_line": 1, "end_line": 200}`
- Edit file safely: `patchcraft-edit {"path": "relative/path.java", "old_str": "exact old text", "new_str": "new text"}`
- Atomic multi-file edit: `patchcraft-apply-batch {"edits": [{"path": "...", "old_str": "...", "new_str": "..."}]}`
- Create file: `patchcraft-create-file {"path": "relative/path.java", "content": "..."}`
Run project build/test commands directly (avoid piping test commands through `tail`/`more`/`Select-Object` so exit codes stay accurate).
Inspect the codebase carefully, make minimal well-tested edits, NEVER modify acceptance tests under `src/test/`, verify all tests pass, and submit via:
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\
"""

DEFAULT_CLOUD_INSTANCE_TEMPLATE = """\
Your working directory is ALREADY `{{ cwd }}` (do NOT prefix commands with `cd`).
Resolve the following software engineering issue:

<task>
{{ task }}
</task>\
"""


class LeaseRejectedTerminalError(RuntimeError):
    """Raised when CraftRuntime permanently rejects a lease claim (e.g. task already terminal/cancelled/404/409)."""


class LeaseAcquisitionTransientError(RuntimeError):
    """Raised when CraftRuntime cannot be reached to acquire an execution lease after bounded retries."""


class BaseCommitUnavailableError(RuntimeError):
    """Raised when a RESUME command cannot verify or recover the task's immutable original base_commit."""


class PatchCraftRedisWorker:
    """Stateless distributed Python worker consuming TaskCommands from CraftRuntime via Redis Stream."""

    def __init__(
        self,
        *,
        redis_client: Any,
        command_stream: str = "agent:commands",
        dead_letter_stream: str | None = None,
        consumer_group: str = "patchcraft-workers",
        consumer_name: str = "worker-1",
        checkpoint_store: CheckpointStore | None = None,
        control_plane_url: str | None = None,
        internal_token: str | None = None,
        max_concurrency: int = 1,
        supported_models: list[str] | None = None,
        capabilities: list[str] | None = None,
        lease_renew_interval_s: float = 20.0,
        require_execution_lease: bool | None = None,
        lease_claim_retries: int = 2,
        lease_claim_backoff_s: float = 0.2,
        enable_default_verifier: bool = True,
        verification_isolation_policy: str = "TRUSTED_LOCAL",
        verification_container_runner: Any | None = None,
        local_archive_dir: Path | str | None = None,
        model_factory: Callable[[TaskCommand], Any] | None = None,
        fast_model_factory: Callable[[TaskCommand], Any] | None = None,
        env_factory: Callable[[TaskCommand], Any] | None = None,
        patch_verifier: Callable[[TaskCommand, PatchExportResult], dict[str, Any]] | None = None,
    ) -> None:
        self._redis = redis_client
        self.command_stream = command_stream
        self.dead_letter_stream = dead_letter_stream or f"{command_stream}:dlq"
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name
        self.control_plane_url = control_plane_url
        self._internal_token = internal_token
        self.max_concurrency = max(1, int(max_concurrency))
        self.supported_models = list(supported_models or ["deepseek-chat"])
        self.capabilities = list(capabilities or ["treesitter", "lsp-diagnostics", "git-worktree", "python-3.13"])
        self.lease_renew_interval_s = max(0.02, float(lease_renew_interval_s))
        self.require_execution_lease = (
            bool(control_plane_url) if require_execution_lease is None else bool(require_execution_lease)
        )
        self.lease_claim_retries = max(0, int(lease_claim_retries))
        self.lease_claim_backoff_s = max(0.01, float(lease_claim_backoff_s))
        self.enable_default_verifier = bool(enable_default_verifier)
        self.verification_isolation_policy = str(verification_isolation_policy or "TRUSTED_LOCAL").strip().upper()
        self._verification_container_runner = verification_container_runner
        self._reclaim_cursor: str = "0-0"
        self._state_lock = threading.Lock()
        self._active_task_ids: set[str] = set()
        self.active_tasks = 0
        self.draining = False
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self.heartbeat_count = 0
        self.heartbeat_errors = 0
        self.local_archive_dir = Path(local_archive_dir) if local_archive_dir else None
        self._checkpoint_store = checkpoint_store or (
            HttpCheckpointStore(control_plane_url, internal_token=internal_token)
            if control_plane_url
            else LocalFileCheckpointStore(Path("runs/worker_checkpoints"))
        )
        self._model_factory = model_factory or self._default_model_factory
        self._fast_model_factory = fast_model_factory or (
            self._default_fast_model_factory if model_factory is None else None
        )
        self._env_factory = env_factory or self._default_env_factory
        self._patch_verifier = patch_verifier

    def ensure_consumer_group(self) -> None:
        try:
            self._redis.xgroup_create(self.command_stream, self.consumer_group, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def _default_model_factory(self, cmd: TaskCommand) -> Any:
        from minisweagent.models.litellm_model import LitellmModel

        llm = cmd.llm_config
        model_name = llm.primary_model if llm else os.getenv("PATCHCRAFT_PRIMARY_MODEL", "deepseek/deepseek-chat")
        model_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "extra_headers": {
                "X-Task-Id": cmd.task_id,
                "X-Tenant-Id": cmd.tenant_id,
                "X-Agent-Role": "executor",
            },
        }
        if llm and llm.base_url:
            model_kwargs["api_base"] = llm.base_url
        if llm and llm.api_key:
            model_kwargs["api_key"] = llm.api_key
        return LitellmModel(
            model_name=model_name,
            context_window=64_000,
            cost_tracking="ignore_errors",
            model_kwargs=model_kwargs,
        )

    def _default_fast_model_factory(self, cmd: TaskCommand) -> Any | None:
        llm = cmd.llm_config
        if llm is None or not llm.fast_model:
            return None
        from minisweagent.models.litellm_model import LitellmModel

        model_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "extra_headers": {
                "X-Task-Id": cmd.task_id,
                "X-Tenant-Id": cmd.tenant_id,
                "X-Agent-Role": "subagent",
            },
        }
        if llm.base_url:
            model_kwargs["api_base"] = llm.base_url
        if llm.api_key:
            model_kwargs["api_key"] = llm.api_key
        return LitellmModel(
            model_name=llm.fast_model,
            context_window=64_000,
            cost_tracking="ignore_errors",
            model_kwargs=model_kwargs,
        )

    def _default_env_factory(self, cmd: TaskCommand) -> Any:
        return AttachableDockerEnvironment(
            container_id=cmd.container_id,
            image="" if cmd.container_id else "python:3.12-slim",
            cwd=cmd.repo_path,
            timeout=cmd.limits.command_timeout_sec,
        )

    def _build_event_sink(self, task_id: str) -> EventSink:
        sinks: list[EventSink] = []
        if self._redis is not None:
            sinks.append(RedisStreamEventSink(self._redis))
        elif hasattr(self._checkpoint_store, "push_event"):
            store = self._checkpoint_store

            class _HttpPushEventSink(EventSink):
                def emit(self, event: Any) -> None:
                    store.push_event(event.task_id, event.model_dump_json())

            sinks.append(_HttpPushEventSink())
        if self.local_archive_dir is not None:
            sinks.append(JsonlEventSink(self.local_archive_dir / f"{task_id}.jsonl"))
        if len(sinks) == 1:
            return sinks[0]
        if sinks:
            return CompositeEventSink(sinks)
        return NullEventSink()

    def _acquire_execution_lease_strict(
        self,
        task_id: str,
        *,
        command_id: str | None = None,
    ) -> tuple[int | None, int]:
        """Fail-closed lease acquisition (P0 #2.3 & F50): never execute LLM/repo mutations without valid ownership."""
        if not self.require_execution_lease or not hasattr(self._checkpoint_store, "claim_execution_lease"):
            return None, 0

        attempts = 1 + self.lease_claim_retries
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                try:
                    epoch = int(
                        self._checkpoint_store.claim_execution_lease(
                            task_id, self.consumer_name, command_id=command_id
                        )
                    )
                except TypeError as type_exc:
                    if "command_id" not in str(type_exc):
                        raise
                    epoch = int(self._checkpoint_store.claim_execution_lease(task_id, self.consumer_name))
                last_seq = (
                    int(self._checkpoint_store.get_claimed_last_seq_id(task_id))
                    if hasattr(self._checkpoint_store, "get_claimed_last_seq_id")
                    else 0
                )
                return epoch, last_seq
            except requests.HTTPError as http_exc:
                status = getattr(http_exc.response, "status_code", 0) or 0
                if status in (400, 403, 404, 409):
                    raise LeaseRejectedTerminalError(
                        f"Control plane rejected lease claim for {task_id} (HTTP {status})"
                    ) from http_exc
                last_exc = http_exc
            except Exception as exc:
                last_exc = exc
            if attempt < attempts:
                time.sleep(self.lease_claim_backoff_s * attempt)
        raise LeaseAcquisitionTransientError(
            f"Unable to claim execution lease for {task_id} after {attempts} attempt(s): {last_exc}"
        ) from last_exc

    def _capture_task_base_commit(self, env: Any, local_repo: str | None) -> str | None:
        if hasattr(env, "capture_base_commit") and callable(env.capture_base_commit):
            try:
                sha = env.capture_base_commit()
                if sha:
                    return str(sha)
            except Exception:
                pass
        if local_repo:
            return capture_base_commit(local_repo)
        return None

    def _resolve_immutable_base_commit(self, cmd: TaskCommand, env: Any, local_repo: str | None) -> str | None:
        """P0-2 & F13: Preserve original base_commit across pause/resume/in-task commits; never silently reset to HEAD."""
        if cmd.base_commit and cmd.base_commit.strip():
            base = cmd.base_commit.strip()
            if local_repo and (Path(local_repo) / ".git").exists() and not verify_commit_exists(local_repo, base):
                raise BaseCommitUnavailableError(
                    f"Specified base_commit '{base}' does not exist in workspace '{local_repo}'."
                )
            return base

        if cmd.command_type == CommandType.RESUME and cmd.checkpoint_ref:
            ckpt_base: str | None = None
            try:
                ckpt = self._checkpoint_store.load(cmd.task_id, cmd.checkpoint_ref)
                ckpt_base = getattr(ckpt, "base_commit", None)
            except Exception:
                ckpt_base = None
            if ckpt_base and ckpt_base.strip():
                base = ckpt_base.strip()
                if local_repo and (Path(local_repo) / ".git").exists() and not verify_commit_exists(local_repo, base):
                    raise BaseCommitUnavailableError(
                        f"Checkpoint base_commit '{base}' is missing in workspace '{local_repo}'; refusing HEAD fallback."
                    )
                return base
            if local_repo and (Path(local_repo) / ".git").exists():
                raise BaseCommitUnavailableError(
                    f"RESUME command for {cmd.task_id} lacks immutable base_commit in both TaskCommand and checkpoint "
                    f"'{cmd.checkpoint_ref}'; refusing silent HEAD fallback."
                )
            return None

        return self._capture_task_base_commit(env, local_repo)

    def _resolve_verifier(
        self,
        cmd: TaskCommand,
        local_repo: str | None,
    ) -> Callable[[TaskCommand, PatchExportResult], dict[str, Any]] | None:
        if self._patch_verifier is not None:
            return self._patch_verifier
        if (
            self.enable_default_verifier
            and cmd.verification is not None
            and cmd.verification.verify_command
            and local_repo is not None
            and (Path(local_repo) / ".git").exists()
        ):
            iso_policy = self.verification_isolation_policy
            container_runner = self._verification_container_runner
            return lambda c, exp: run_default_patch_verification(
                c, exp, local_repo, isolation_policy=iso_policy, container_runner=container_runner
            )
        return None

    def _export_task_patch(self, env: Any, local_repo: str | None, base_commit: str | None) -> PatchExportResult:
        ref = base_commit or "HEAD"
        if hasattr(env, "export_patch_result") and callable(env.export_patch_result):
            return env.export_patch_result(base_ref=ref)
        if local_repo and (Path(local_repo) / ".git").exists():
            return export_git_patch(local_repo, base_ref=ref, include_untracked=True)
        if hasattr(env, "export_patch") and callable(env.export_patch):
            try:
                text = str(
                    env.export_patch(base_ref=ref)
                    if "base_ref" in env.export_patch.__code__.co_varnames
                    else env.export_patch() or ""
                )
            except Exception as exc:
                return PatchExportResult(ok=False, base_commit=ref, error=f"export_patch failed: {exc}")
            import hashlib

            return PatchExportResult(
                ok=True,
                patch_text=text,
                base_commit=ref,
                is_empty=not text.strip(),
                has_binary=("GIT binary patch" in text),
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        return PatchExportResult(ok=True, patch_text="", base_commit=ref, is_empty=True, sha256="")

    def _deliver_artifacts_before_finish(
        self,
        cmd: TaskCommand,
        env: Any,
        local_repo: str | None,
        base_commit: str | None,
        exit_extra: dict[str, Any],
        lease_lost: threading.Event | None,
    ) -> dict[str, Any]:
        """P0-1, P0-2, F17, F20: Export, persist, and independently verify STRICTLY BEFORE TASK_FINISHED."""
        if lease_lost is not None and lease_lost.is_set():
            return {
                "ok": False,
                "exit_status": "LeaseLost",
                "reason": "execution_lease_lost_before_delivery",
                "repair_verdict": "ARTIFACT_FAILED",
                "error": "Worker lost PEL ownership before delivering artifacts.",
                "verified": False,
            }

        has_uploader = hasattr(self._checkpoint_store, "upload_artifact")
        verifier_fn = self._resolve_verifier(cmd, local_repo)
        strict_mode = (
            cmd.verification is not None and cmd.verification.mode == VerificationMode.STRICT_TESTS
        )

        if not has_uploader and verifier_fn is None and not strict_mode:
            return {"ok": True}

        export_res = self._export_task_patch(env, local_repo, base_commit)
        if not export_res.ok:
            return {
                "ok": False,
                "exit_status": "PatchExportFailed",
                "reason": "patch_export_failed",
                "repair_verdict": "ARTIFACT_FAILED",
                "error": export_res.error,
                "verified": False,
            }

        effective_base = export_res.base_commit or base_commit or "HEAD"
        uploaded_sha = export_res.sha256
        is_verified = False
        repair_verdict = "NO_CHANGES" if export_res.is_empty else "SUBMITTED_UNVERIFIED"
        verdict_reason = ""

        if has_uploader and not export_res.is_empty:
            try:
                meta = self._checkpoint_store.upload_artifact(
                    cmd.task_id,
                    "PATCH",
                    export_res.patch_text,
                    filename="changes.patch",
                    verified=False,  # P0 #2.4: NEVER self-certify raw patch uploads!
                    base_commit=effective_base,
                )
                uploaded_sha = str(meta.get("sha256Checksum") or export_res.sha256)
            except Exception as exc:
                return {
                    "ok": False,
                    "exit_status": "ArtifactDeliveryFailed",
                    "reason": "patch_upload_failed",
                    "repair_verdict": "ARTIFACT_FAILED",
                    "error": f"Failed uploading changes.patch: {exc}",
                    "verified": False,
                }

        if verifier_fn is not None:
            try:
                ver_res = dict(verifier_fn(cmd, export_res) or {})
            except Exception as exc:
                ver_res = {"verified": False, "error": f"Verifier exception: {exc}", "exit_code": 1}

            ver_ok = bool(ver_res.get("verified", False))
            already_resolved = bool(ver_res.get("already_resolved", False)) and export_res.is_empty and ver_ok
            repair_verdict = (
                "ALREADY_RESOLVED"
                if already_resolved
                else (
                    "VERIFIED"
                    if ver_ok
                    else str(ver_res.get("repair_verdict") or ("NO_CHANGES" if export_res.is_empty else "VERIFICATION_FAILED"))
                )
            )
            default_outcome = (
                "ALREADY_RESOLVED"
                if already_resolved
                else (
                    "VERIFIED_FIX"
                    if ver_ok
                    else ("NO_CHANGES" if export_res.is_empty else "TARGET_TEST_FAILED")
                )
            )
            raw_baseline_reproduced = ver_res.get("baseline_reproduced")
            if raw_baseline_reproduced is None:
                pre_code = ver_res.get("pre_test_exit_code")
                baseline_reproduced = bool(
                    isinstance(pre_code, int) and pre_code not in (0, 5, 124, 127, 9009)
                )
            else:
                baseline_reproduced = bool(raw_baseline_reproduced)

            from patchcraft.contracts.verification_report import VerificationReportPayload

            report_model = VerificationReportPayload(
                schema_version="1.0",
                task_id=cmd.task_id,
                revision_id=ver_res.get("revision_id"),
                verification_run_id=ver_res.get("verification_run_id"),
                base_commit=effective_base,
                patch_sha256=uploaded_sha if not export_res.is_empty else (uploaded_sha or None),
                verified=ver_ok,
                already_resolved=already_resolved,
                baseline_reproduced=baseline_reproduced,
                outcome_category=str(ver_res.get("outcome_category") or default_outcome),
                repair_verdict=repair_verdict,
                verify_command=ver_res.get("verify_command", ""),
                regression_command=ver_res.get("regression_command", ""),
                pre_test_exit_code=ver_res.get("pre_test_exit_code"),
                post_test_exit_code=ver_res.get("post_test_exit_code", ver_res.get("exit_code")),
                regression_exit_code=ver_res.get("regression_exit_code"),
                isolation_mode=str(ver_res.get("isolation_mode") or "git_worktree_local"),
                environment=ver_res.get("environment", ""),
                verifier_version=str(ver_res.get("verifier_version") or "1.1"),
                error=str(ver_res.get("error") or ""),
            )
            ver_payload = report_model.model_dump()
            if has_uploader:
                try:
                    self._checkpoint_store.upload_artifact(
                        cmd.task_id,
                        "VERIFICATION_REPORT",
                        json.dumps(ver_payload, indent=2),
                        filename="verification.json",
                        verified=ver_ok,
                        base_commit=effective_base,
                        target_patch_sha256=uploaded_sha if not export_res.is_empty else None,
                    )
                except Exception as exc:
                    return {
                        "ok": False,
                        "exit_status": "ArtifactDeliveryFailed",
                        "reason": "verification_upload_failed",
                        "repair_verdict": "ARTIFACT_FAILED",
                        "error": f"Failed uploading verification.json: {exc}",
                        "verified": False,
                    }
            if not ver_ok:
                return {
                    "ok": False,
                    "exit_status": "VerificationFailed",
                    "reason": "independent_verification_failed",
                    "repair_verdict": repair_verdict,
                    "error": str(ver_res.get("error") or "Independent patch verification failed."),
                    "artifact_sha256": uploaded_sha,
                    "base_commit": effective_base,
                    "verified": False,
                }
            is_verified = True
            verdict_reason = (
                "Clean base_commit already satisfies target acceptance tests"
                if already_resolved
                else f"Patch {uploaded_sha[:12]} passed target verification"
            )
        elif strict_mode:
            return {
                "ok": False,
                "exit_status": "VerifierMissing",
                "reason": "verifier_missing_for_strict_task",
                "repair_verdict": "VERIFICATION_FAILED",
                "error": "STRICT_TESTS task requires an active verifier and verify_command.",
                "artifact_sha256": uploaded_sha,
                "base_commit": effective_base,
                "verified": False,
            }
        else:
            verdict_reason = (
                "Empty diff without baseline resolution proof"
                if export_res.is_empty
                else "Patch persisted without independent verification (mode=OPTIONAL)"
            )

        if has_uploader and not export_res.is_empty:
            summary_md = (
                f"# Deliverable Summary — `{cmd.task_id}`\n\n"
                f"- **Base Commit**: `{effective_base}`\n"
                f"- **Patch SHA-256**: `{uploaded_sha}`\n"
                f"- **Repair Verdict**: `{repair_verdict}`\n"
                f"- **Verified**: `{is_verified}`\n"
                f"- **Worker**: `{self.consumer_name}`\n"
            )
            try:
                self._checkpoint_store.upload_artifact(
                    cmd.task_id,
                    "SUMMARY",
                    summary_md,
                    filename="summary.md",
                    verified=is_verified,
                    base_commit=effective_base,
                )
            except Exception as exc:
                logger.warning("Non-fatal summary.md upload warning for %s: %s", cmd.task_id, exc)

        return {
            "ok": True,
            "artifact_sha256": uploaded_sha,
            "base_commit": effective_base,
            "verified": is_verified,
            "patch_empty": export_res.is_empty,
            "repair_verdict": repair_verdict,
            "verdict_reason": verdict_reason,
        }

    def _handle_verify_command(
        self,
        cmd: TaskCommand,
        *,
        lease_lost: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Execute a zero-LLM pinned VERIFY command (WAVE2_REVIEW §3.1 & F43).

        NEVER instantiates a model or enters the Agent reasoning loop:
        1. Transitions the pinned VerificationRun PENDING -> RUNNING.
        2. Downloads the exact pinned Revision patch and verifies SHA-256 integrity.
        3. Runs the clean-base verifier (local worktree or Docker container) without mutating the patch.
        4. Submits the structured VerificationReportPayload bound to `verification_run_id`,
           or explicitly fails the run on error/timeout so runs NEVER hang in PENDING.
        """
        import hashlib

        run_id = (cmd.verification_run_id or "").strip()
        rev_id = (cmd.revision_id or "").strip()
        target_sha = (cmd.target_patch_sha256 or "").strip()
        base_commit = (cmd.base_commit or "").strip() or "HEAD"
        local_repo = cmd.repo_path if cmd.repo_path and Path(cmd.repo_path).is_dir() else None

        if lease_lost is not None and lease_lost.is_set():
            return {"exit_status": "LeaseLost", "task_id": cmd.task_id, "llm_calls": 0}

        if not run_id:
            return {
                "exit_status": "VerifyInvalidCommand",
                "task_id": cmd.task_id,
                "error": "VERIFY command missing verification_run_id",
                "llm_calls": 0,
            }

        def _fail_run(category: str, message: str) -> dict[str, Any]:
            if hasattr(self._checkpoint_store, "fail_verification_run"):
                try:
                    self._checkpoint_store.fail_verification_run(
                        cmd.task_id,
                        run_id,
                        worker_id=self.consumer_name,
                        outcome_category=category,
                        error_message=message,
                    )
                except Exception as exc:
                    logger.warning("Failed reporting VERIFY failure for %s/%s: %s", cmd.task_id, run_id, exc)
            return {
                "exit_status": "VerificationFailed",
                "task_id": cmd.task_id,
                "verification_run_id": run_id,
                "verified": False,
                "outcome_category": category,
                "error": message,
                "llm_calls": 0,
            }

        if hasattr(self._checkpoint_store, "start_verification_run"):
            try:
                self._checkpoint_store.start_verification_run(cmd.task_id, run_id, self.consumer_name)
            except requests.HTTPError as http_exc:
                status = getattr(http_exc.response, "status_code", 0) or 0
                if status in (404, 409):
                    return {
                        "exit_status": "VerifyRunSkipped",
                        "task_id": cmd.task_id,
                        "verification_run_id": run_id,
                        "error": f"Control plane rejected run start (HTTP {status})",
                        "llm_calls": 0,
                    }
                return _fail_run("ENV_ERROR", f"Failed starting verification run: {http_exc}")
            except Exception as exc:
                return _fail_run("ENV_ERROR", f"Failed starting verification run: {exc}")

        patch_text = ""
        downloaded_sha = target_sha
        if rev_id and hasattr(self._checkpoint_store, "download_revision_patch"):
            try:
                patch_text, dl_sha, dl_base = self._checkpoint_store.download_revision_patch(cmd.task_id, rev_id)
                if dl_base:
                    base_commit = dl_base
                actual_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()
                if target_sha and actual_sha.lower() != target_sha.lower():
                    return _fail_run(
                        "ENV_ERROR",
                        f"Downloaded revision patch SHA mismatch: expected {target_sha}, got {actual_sha}",
                    )
                downloaded_sha = dl_sha or actual_sha
            except Exception as exc:
                return _fail_run("ENV_ERROR", f"Failed downloading pinned revision {rev_id}: {exc}")

        verifier_fn = self._resolve_verifier(cmd, local_repo)
        if verifier_fn is None:
            return _fail_run(
                "ENV_ERROR",
                f"No verifier available for VERIFY run {run_id} (repo_path={cmd.repo_path})",
            )

        export_res = PatchExportResult(
            ok=True,
            patch_text=patch_text,
            base_commit=base_commit,
            is_empty=not patch_text.strip(),
            has_binary=("GIT binary patch" in patch_text),
            sha256=downloaded_sha,
        )

        try:
            ver_res = dict(verifier_fn(cmd, export_res) or {})
        except Exception as exc:
            return _fail_run("ENV_ERROR", f"Verifier raised exception during VERIFY run {run_id}: {exc}")

        ver_ok = bool(ver_res.get("verified", False))
        already_resolved = bool(ver_res.get("already_resolved", False)) and export_res.is_empty and ver_ok
        repair_verdict = (
            "ALREADY_RESOLVED"
            if already_resolved
            else ("VERIFIED" if ver_ok else str(ver_res.get("repair_verdict") or "VERIFICATION_FAILED"))
        )
        default_outcome = (
            "ALREADY_RESOLVED" if already_resolved else ("VERIFIED_FIX" if ver_ok else "TARGET_TEST_FAILED")
        )
        pre_code = ver_res.get("pre_test_exit_code")
        raw_baseline = ver_res.get("baseline_reproduced")
        baseline_reproduced = (
            bool(isinstance(pre_code, int) and pre_code not in (0, 5, 124, 127, 9009))
            if raw_baseline is None
            else bool(raw_baseline)
        )

        from patchcraft.contracts.verification_report import VerificationReportPayload

        report_model = VerificationReportPayload(
            schema_version="1.0",
            task_id=cmd.task_id,
            revision_id=rev_id or ver_res.get("revision_id"),
            verification_run_id=run_id,
            base_commit=base_commit,
            patch_sha256=downloaded_sha or None,
            verified=ver_ok,
            already_resolved=already_resolved,
            baseline_reproduced=baseline_reproduced,
            outcome_category=str(ver_res.get("outcome_category") or default_outcome),
            repair_verdict=repair_verdict,
            verify_command=str(ver_res.get("verify_command") or (cmd.verification.verify_command if cmd.verification else "") or ""),
            regression_command=str(ver_res.get("regression_command") or (cmd.verification.regression_command if cmd.verification else "") or ""),
            pre_test_exit_code=pre_code,
            post_test_exit_code=ver_res.get("post_test_exit_code", ver_res.get("exit_code")),
            regression_exit_code=ver_res.get("regression_exit_code"),
            isolation_mode=str(ver_res.get("isolation_mode") or "git_worktree_local"),
            environment=str(ver_res.get("environment") or ""),
            verifier_version=str(ver_res.get("verifier_version") or "1.1"),
            error=str(ver_res.get("error") or ""),
        )
        report_json = json.dumps(report_model.model_dump(), indent=2)

        try:
            if hasattr(self._checkpoint_store, "submit_verification_run_report"):
                self._checkpoint_store.submit_verification_run_report(
                    cmd.task_id,
                    run_id,
                    report_json,
                    verified=ver_ok,
                    base_commit=base_commit,
                    target_patch_sha256=downloaded_sha or None,
                    worker_id=self.consumer_name,
                )
            elif hasattr(self._checkpoint_store, "upload_artifact"):
                self._checkpoint_store.upload_artifact(
                    cmd.task_id,
                    "VERIFICATION_REPORT",
                    report_json,
                    filename="verification.json",
                    verified=ver_ok,
                    base_commit=base_commit,
                    target_patch_sha256=downloaded_sha or None,
                )
        except Exception as exc:
            return _fail_run("ENV_ERROR", f"Failed submitting VERIFY report for run {run_id}: {exc}")

        return {
            "exit_status": "Verified" if ver_ok else "VerificationFailed",
            "task_id": cmd.task_id,
            "revision_id": rev_id,
            "verification_run_id": run_id,
            "patch_sha256": downloaded_sha,
            "verified": ver_ok,
            "outcome_category": report_model.outcome_category,
            "llm_calls": 0,
        }

    def poll_http_commands_once(self, *, limit: int = 1) -> list[dict[str, Any]]:
        """Poll and execute pending TaskCommands directly via CraftRuntime /internal/commands/poll (Wave 2.5C)."""
        if self.draining or not hasattr(self._checkpoint_store, "poll_pending_commands"):
            return []
        raw_cmds = self._checkpoint_store.poll_pending_commands(limit=limit)
        results: list[dict[str, Any]] = []
        for raw in raw_cmds:
            cmd = TaskCommand.model_validate(raw)
            try:
                res = self.handle_command(cmd)
                results.append(res)
            except LeaseRejectedTerminalError as term_exc:
                logger.info("Skipped duplicate/terminal HTTP command %s: %s", cmd.command_id, term_exc)
                results.append({"exit_status": "LeaseRejected", "task_id": cmd.task_id, "error": str(term_exc)})
        return results

    def handle_command(
        self,
        cmd: TaskCommand,
        *,
        lease_lost: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Execute a single START, RESUME, VERIFY, or CANCEL TaskCommand statelessly with strict lease fencing."""
        if cmd.command_type == CommandType.CANCEL:
            logger.info("Received CANCEL for task %s", cmd.task_id)
            return {"exit_status": "Cancelled", "task_id": cmd.task_id}

        if cmd.command_type == CommandType.VERIFY:
            return self._handle_verify_command(cmd, lease_lost=lease_lost)

        if lease_lost is not None and lease_lost.is_set():
            return {"exit_status": "LeaseLost", "task_id": cmd.task_id}

        # P0 #2.3 & F50: Acquire execution lease BEFORE constructing model/env or executing any step!
        claimed_epoch, claimed_last_seq = self._acquire_execution_lease_strict(
            cmd.task_id, command_id=cmd.command_id
        )
        local_repo = cmd.repo_path if cmd.repo_path and Path(cmd.repo_path).is_dir() else None
        sink = self._build_event_sink(cmd.task_id)

        # P0-1 & F17: Fail fast BEFORE burning LLM budget when STRICT_TESTS lacks a verifier!
        strict_mode = (
            cmd.verification is not None and cmd.verification.mode == VerificationMode.STRICT_TESTS
        )
        if strict_mode and self._resolve_verifier(cmd, local_repo) is None:
            from patchcraft.contracts.events import AgentEvent

            err_msg = (
                "STRICT_TESTS policy requires a configured verifier and verify_command "
                "(aborted before LLM execution to avoid wasted token budget)."
            )
            sink.emit(
                AgentEvent(
                    task_id=cmd.task_id,
                    seq_id=claimed_last_seq + 1,
                    step_count=0,
                    event_type=EventType.TASK_FAILED,
                    trace_id=getattr(cmd, "trace_id", None),
                    execution_epoch=claimed_epoch,
                    worker_id=self.consumer_name if claimed_epoch is not None else None,
                    payload={
                        "exit_status": "VerifierMissing",
                        "reason": "verifier_missing_for_strict_task",
                        "repair_verdict": "VERIFICATION_FAILED",
                        "error": err_msg,
                        "verified": False,
                    },
                )
            )
            sink.flush()
            sink.close()
            return {
                "exit_status": "VerifierMissing",
                "reason": "verifier_missing_for_strict_task",
                "repair_verdict": "VERIFICATION_FAILED",
                "error": err_msg,
                "verified": False,
            }

        env = self._env_factory(cmd)
        # Allow env_factory to isolate each task inside its own detached Git worktree (env.cwd or env.config.cwd)
        env_cwd = getattr(env, "cwd", None) or getattr(getattr(env, "config", None), "cwd", None)
        work_repo = str(env_cwd) if env_cwd and Path(str(env_cwd)).is_dir() else local_repo
        try:
            base_commit = self._resolve_immutable_base_commit(cmd, env, work_repo)
        except BaseCommitUnavailableError as base_exc:
            from patchcraft.contracts.events import AgentEvent

            sink.emit(
                AgentEvent(
                    task_id=cmd.task_id,
                    seq_id=claimed_last_seq + 1,
                    step_count=0,
                    event_type=EventType.TASK_FAILED,
                    trace_id=getattr(cmd, "trace_id", None),
                    execution_epoch=claimed_epoch,
                    worker_id=self.consumer_name if claimed_epoch is not None else None,
                    payload={
                        "exit_status": "BaseCommitUnavailable",
                        "reason": "base_commit_unavailable",
                        "repair_verdict": "ARTIFACT_FAILED",
                        "error": str(base_exc),
                        "verified": False,
                    },
                )
            )
            sink.flush()
            sink.close()
            cleanup = getattr(env, "cleanup", None)
            if callable(cleanup):
                cleanup()
            return {
                "exit_status": "BaseCommitUnavailable",
                "reason": "base_commit_unavailable",
                "repair_verdict": "ARTIFACT_FAILED",
                "error": str(base_exc),
                "verified": False,
            }

        model = self._model_factory(cmd)
        fast_model = self._fast_model_factory(cmd) if self._fast_model_factory is not None else None

        def _cancel_probe() -> bool:
            if lease_lost is not None and lease_lost.is_set():
                return True
            if hasattr(self._checkpoint_store, "send_heartbeat"):
                return bool(self._checkpoint_store.send_heartbeat(cmd.task_id))
            return False

        from patchcraft.guards.submission import SubmissionGuardConfig

        agent = PatchCraftAgent(
            model=model,
            fast_model=fast_model,
            env=env,
            event_sink=sink,
            checkpoint_store=self._checkpoint_store,
            cancellation_checker=_cancel_probe,
            pre_finalize_hook=lambda extra: self._deliver_artifacts_before_finish(
                cmd, env, work_repo, base_commit, extra, lease_lost
            ),
            execution_epoch=claimed_epoch,
            worker_id=self.consumer_name if claimed_epoch is not None else None,
            initial_seq_id=claimed_last_seq,
            base_commit=base_commit,
            expected_regression_command=(
                cmd.verification.regression_command if cmd.verification is not None else None
            ),
            task_id=cmd.task_id,
            trace_id=getattr(cmd, "trace_id", None),
            step_limit=cmd.limits.max_steps,
            cost_limit=cmd.limits.max_cost_usd,
            policy=cmd.policy,
            enable_repo_map=work_repo is not None,
            repo_root_for_map=work_repo,
            workspace_root_for_editor=work_repo,
            enable_edit_semantic_lint=True,
            submission_guard=SubmissionGuardConfig(enabled=work_repo is not None),
            system_template=DEFAULT_CLOUD_SYSTEM_TEMPLATE,
            instance_template=DEFAULT_CLOUD_INSTANCE_TEMPLATE,
            context={
                "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
                "threshold": 0.65,
                "keep_recent_turns": 3,
            },
        )

        with self._state_lock:
            self._active_task_ids.add(cmd.task_id)
            self.active_tasks = len(self._active_task_ids)
        try:
            if cmd.command_type == CommandType.START:
                return agent.run(cmd.problem_statement or "")
            if cmd.command_type == CommandType.RESUME:
                if not cmd.checkpoint_ref:
                    raise ValueError("RESUME command requires checkpoint_ref.")
                return agent.resume_from_checkpoint(
                    cmd.checkpoint_ref,
                    approval_decision=cmd.approval_decision,
                    min_seq_id=claimed_last_seq,
                )
            raise ValueError(f"Unsupported command type: {cmd.command_type}")
        except Exception as exc:
            logger.exception("Worker failed processing task %s", cmd.task_id)
            agent.emit_event(EventType.TASK_FAILED, {"error": str(exc), "exit_status": type(exc).__name__})
            raise
        finally:
            with self._state_lock:
                self._active_task_ids.discard(cmd.task_id)
                self.active_tasks = len(self._active_task_ids)
            sink.flush()
            sink.close()
            cleanup = getattr(env, "cleanup", None)
            if callable(cleanup):
                cleanup()

    def _owns_pel_message(self, stream_name: str, msg_id: Any) -> str:
        """Verify PEL ownership status cleanly: returns 'OWNED', 'LOST', 'UNKNOWN', or 'UNSUPPORTED'."""
        if not hasattr(self._redis, "xpending_range"):
            return "UNSUPPORTED"
        try:
            entries = self._redis.xpending_range(
                stream_name,
                self.consumer_group,
                min=msg_id,
                max=msg_id,
                count=1,
            )
        except Exception as exc:
            logger.warning("XPENDING ownership probe uncertain for %s (fail-closed): %s", msg_id, exc)
            return "UNKNOWN"
        if not entries:
            return "LOST"
        first = entries[0]
        owner = first.get("consumer") if isinstance(first, dict) else getattr(first, "consumer", None)
        if isinstance(owner, bytes):
            owner = owner.decode("utf-8", errors="replace")
        return "OWNED" if str(owner) == self.consumer_name else "LOST"

    def _atomic_renew_pel(self, stream_name: str, msg_id: Any) -> str:
        """Atomically verify ownership and renew PEL idle timer via Redis Lua (P0-3 / F15 / F16).

        Returns 'RENEWED', 'LOST', or 'UNKNOWN' (never steals or acts on uncertain ownership!).
        """
        if hasattr(self._redis, "eval"):
            try:
                res = self._redis.eval(
                    _LUA_OWNED_RENEW,
                    1,
                    stream_name,
                    self.consumer_group,
                    self.consumer_name,
                    str(msg_id),
                )
                return "RENEWED" if int(res or 0) == 1 else "LOST"
            except Exception as exc:
                logger.warning("Atomic Lua PEL renewal uncertain for %s (fail-closed): %s", msg_id, exc)
                return "UNKNOWN"

        status = self._owns_pel_message(stream_name, msg_id)
        if status == "LOST":
            return "LOST"
        if status == "UNKNOWN":
            return "UNKNOWN"
        try:
            if hasattr(self._redis, "xclaim"):
                self._redis.xclaim(
                    stream_name,
                    self.consumer_group,
                    self.consumer_name,
                    min_idle_time=0,
                    message_ids=[msg_id],
                )
            return "RENEWED"
        except Exception as exc:
            logger.debug("PEL XCLAIM lease refresh failed for %s: %s", msg_id, exc)
            return "UNKNOWN"

    def _atomic_ack_if_owned(self, stream_name: str, msg_id: Any, lease_lost: threading.Event) -> bool:
        """Atomically verify ownership and XACK via Redis Lua; fail-closed on UNKNOWN or LOST (F15 / F16)."""
        if lease_lost.is_set():
            return False
        if hasattr(self._redis, "eval"):
            try:
                res = self._redis.eval(
                    _LUA_OWNED_ACK,
                    1,
                    stream_name,
                    self.consumer_group,
                    self.consumer_name,
                    str(msg_id),
                )
                if int(res or 0) >= 1:
                    return True
                lease_lost.set()
                return False
            except Exception as exc:
                logger.warning("Atomic Lua XACK uncertain for %s; refusing blind XACK (F16): %s", msg_id, exc)
                return False

        status = self._owns_pel_message(stream_name, msg_id)
        if status == "LOST":
            lease_lost.set()
            return False
        if status == "UNKNOWN":
            # F16: Never blindly ACK when ownership cannot be confirmed!
            return False
        self._redis.xack(stream_name, self.consumer_group, msg_id)
        return True

    def _start_pel_lease_renewer(
        self,
        stream_name: str,
        msg_id: Any,
        task_id: str,
        lease_lost: threading.Event,
    ) -> tuple[threading.Event, threading.Thread]:
        stop_ev = threading.Event()
        interval = self.lease_renew_interval_s

        def _renew() -> None:
            while not stop_ev.wait(interval):
                outcome = self._atomic_renew_pel(stream_name, msg_id)
                if outcome == "LOST":
                    logger.warning(
                        "Worker %s lost PEL ownership of %s (task %s); stopping renewal without reclaiming.",
                        self.consumer_name,
                        msg_id,
                        task_id,
                    )
                    lease_lost.set()
                    return
                if outcome == "UNKNOWN":
                    # F16: Fail-closed — do not renew or reclaim while ownership is unknown; retry on next tick
                    continue
                try:
                    if hasattr(self._checkpoint_store, "send_heartbeat"):
                        self._checkpoint_store.send_heartbeat(task_id)
                except Exception:
                    pass

        t = threading.Thread(target=_renew, name=f"pel-lease-{task_id[:12]}", daemon=True)
        t.start()
        return stop_ev, t

    def _process_stream_entry(self, stream_name: str, msg_id: Any, fields: dict[Any, Any]) -> bool:
        raw_payload = fields.get("payload") or fields.get(b"payload")
        if isinstance(raw_payload, bytes):
            raw_payload = raw_payload.decode("utf-8", errors="replace")
        lease_stop: threading.Event | None = None
        lease_thread: threading.Thread | None = None
        lease_lost = threading.Event()
        try:
            # P0-3 pre-execution ownership check: abort before invoking LLM if message already lost ownership!
            pre_status = self._owns_pel_message(stream_name, msg_id)
            if pre_status == "LOST":
                logger.warning("Skipping command %s: PEL ownership already transferred before start.", msg_id)
                lease_lost.set()
                return False
            if pre_status == "UNKNOWN":
                logger.warning("Deferring command %s: PEL ownership uncertain before start (F16).", msg_id)
                return False

            if not raw_payload:
                raise ValueError(f"Missing 'payload' field in command entry {msg_id}")
            cmd = TaskCommand.model_validate_json(str(raw_payload))
            lease_stop, lease_thread = self._start_pel_lease_renewer(stream_name, msg_id, cmd.task_id, lease_lost)
            try:
                self.handle_command(cmd, lease_lost=lease_lost)
            except TypeError as type_exc:
                if "lease_lost" not in str(type_exc):
                    raise
                self.handle_command(cmd)
            acked = self._atomic_ack_if_owned(stream_name, msg_id, lease_lost)
            return acked and not lease_lost.is_set()
        except LeaseRejectedTerminalError as term_exc:
            logger.info("Skipping stale/terminal command %s (%s); acknowledging cleanly.", msg_id, term_exc)
            self._atomic_ack_if_owned(stream_name, msg_id, lease_lost)
            return False
        except LeaseAcquisitionTransientError as trans_exc:
            logger.warning(
                "Leaving command %s unacknowledged after transient lease failure (0 model calls): %s",
                msg_id,
                trans_exc,
            )
            return False
        except Exception as exc:
            if lease_lost.is_set() or self._owns_pel_message(stream_name, msg_id) in ("LOST", "UNKNOWN"):
                logger.warning(
                    "Worker %s does not hold confirmed ownership of %s during failure (%s); skipping DLQ & XACK.",
                    self.consumer_name,
                    msg_id,
                    exc,
                )
                return False
            logger.error("Failed processing command %s; routing to DLQ %s: %s", msg_id, self.dead_letter_stream, exc)
            self._redis.xadd(
                self.dead_letter_stream,
                {
                    "original_id": str(msg_id),
                    "consumer": self.consumer_name,
                    "error": str(exc)[:500],
                    "payload": str(raw_payload or "")[:4000],
                },
            )
            self._atomic_ack_if_owned(stream_name, msg_id, lease_lost)
            return False
        finally:
            if lease_stop is not None:
                lease_stop.set()
            if lease_thread is not None and lease_thread.is_alive():
                lease_thread.join(timeout=1.0)

    def send_fleet_heartbeat(self, *, timeout_sec: float = 5.0) -> dict[str, Any]:
        """Register/refresh this worker node in CraftRuntime V13/V14 Worker Registry and sync remote drain state."""
        if not self.control_plane_url:
            return {"workerId": self.consumer_name, "draining": self.draining, "status": "LOCAL"}
        url = f"{self.control_plane_url.rstrip('/')}/internal/workers/heartbeat"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._internal_token:
            headers["X-Craft-Internal-Token"] = self._internal_token
        with self._state_lock:
            active_now = self.active_tasks
        resp = requests.post(
            url,
            headers=headers,
            json={
                "workerId": self.consumer_name,
                "hostname": socket.gethostname(),
                "version": "0.1.0",
                "supportedModels": self.supported_models,
                "capabilities": self.capabilities,
                "maxConcurrency": self.max_concurrency,
                "activeTasks": active_now,
            },
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        self.draining = bool(data.get("draining", False))
        self.heartbeat_count += 1
        return data

    @property
    def heartbeat_loop_running(self) -> bool:
        return self._heartbeat_thread is not None and self._heartbeat_thread.is_alive()

    def start_fleet_heartbeat_loop(self, *, interval_s: float = 15.0, timeout_sec: float = 5.0) -> threading.Thread:
        """Start a daemon thread periodically reporting fleet liveness & syncing remote drain state."""
        if self.heartbeat_loop_running and self._heartbeat_thread is not None:
            return self._heartbeat_thread
        self._heartbeat_stop.clear()
        clamped_interval = max(0.05, float(interval_s))

        def _beat_once() -> None:
            try:
                self.send_fleet_heartbeat(timeout_sec=timeout_sec)
            except Exception as exc:
                self.heartbeat_errors += 1
                logger.warning("Fleet heartbeat failed for %s: %s", self.consumer_name, exc)

        def _loop() -> None:
            _beat_once()
            while not self._heartbeat_stop.wait(clamped_interval):
                _beat_once()

        t = threading.Thread(
            target=_loop,
            name=f"patchcraft-hb-{self.consumer_name}",
            daemon=True,
        )
        self._heartbeat_thread = t
        t.start()
        return t

    def stop_fleet_heartbeat_loop(self, *, join_timeout_s: float = 2.0) -> None:
        """Signal the background fleet heartbeat daemon to stop cleanly."""
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=join_timeout_s)
        self._heartbeat_thread = None

    def poll_once(self, *, block_ms: int = 1000, count: int = 1) -> int:
        """Consume up to `count` pending commands from Redis Stream, idling cleanly without spin when drained."""
        if self.draining:
            time.sleep(min(max(block_ms, 50), 500) / 1000.0)
            return 0
        entries = self._redis.xreadgroup(
            self.consumer_group,
            self.consumer_name,
            {self.command_stream: ">"},
            count=count,
            block=block_ms,
        )
        processed = 0
        for stream_name, messages in entries or []:
            for msg_id, fields in messages:
                if self._process_stream_entry(str(stream_name), msg_id, fields):
                    processed += 1
        return processed

    def reclaim_stale_pending(self, *, min_idle_ms: int = 60_000, count: int = 1) -> int:
        """Reclaim orphaned PEL commands left behind by crashed worker pods via Redis XAUTOCLAIM.

        Serial-safe by default (`count=1` capped to `max_concurrency`, P0-3 / F14) with persistent
        scan cursor advancement and automatic disablement while draining.
        """
        if self.draining:
            return 0
        effective_count = max(1, min(int(count), self.max_concurrency))
        res = self._redis.xautoclaim(
            self.command_stream,
            self.consumer_group,
            self.consumer_name,
            min_idle_time=min_idle_ms,
            start_id=self._reclaim_cursor,
            count=effective_count,
        )
        if isinstance(res, (tuple, list)) and len(res) >= 2:
            next_cursor = res[0]
            if isinstance(next_cursor, bytes):
                next_cursor = next_cursor.decode("utf-8", errors="replace")
            self._reclaim_cursor = str(next_cursor or "0-0")
            messages = res[1]
        else:
            messages = []
        reclaimed = 0
        for msg_id, fields in messages:
            if self._process_stream_entry(self.command_stream, msg_id, fields):
                reclaimed += 1
        return reclaimed
