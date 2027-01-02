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
from patchcraft.contracts.command import CommandType, TaskCommand
from patchcraft.contracts.events import EventType
from patchcraft.environments.attachable_docker import AttachableDockerEnvironment
from patchcraft.environments.patch_export import PatchExportResult, capture_base_commit, export_git_patch
from patchcraft.sinks.base import CompositeEventSink, EventSink
from patchcraft.sinks.jsonl import JsonlEventSink
from patchcraft.sinks.redis_stream import RedisStreamEventSink

logger = logging.getLogger("patchcraft.worker")

DEFAULT_CLOUD_SYSTEM_TEMPLATE = """\
You are PatchCraft, an autonomous software engineering agent managed by CraftRuntime.
Inspect the codebase carefully, make minimal well-tested edits, verify all tests pass, and submit via:
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\
"""

DEFAULT_CLOUD_INSTANCE_TEMPLATE = """\
Resolve the following software engineering issue inside {{ cwd }}:

<task>
{{ task }}
</task>\
"""


class LeaseRejectedTerminalError(RuntimeError):
    """Raised when CraftRuntime permanently rejects a lease claim (e.g. task already terminal/cancelled/404/409)."""


class LeaseAcquisitionTransientError(RuntimeError):
    """Raised when CraftRuntime cannot be reached to acquire an execution lease after bounded retries."""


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
        max_concurrency: int = 4,
        supported_models: list[str] | None = None,
        capabilities: list[str] | None = None,
        lease_renew_interval_s: float = 20.0,
        require_execution_lease: bool | None = None,
        lease_claim_retries: int = 2,
        lease_claim_backoff_s: float = 0.2,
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
        redis_sink = RedisStreamEventSink(self._redis)
        if self.local_archive_dir is None:
            return redis_sink
        return CompositeEventSink([redis_sink, JsonlEventSink(self.local_archive_dir / f"{task_id}.jsonl")])

    def _acquire_execution_lease_strict(self, task_id: str) -> tuple[int | None, int]:
        """Fail-closed lease acquisition (P0 #2.3): never execute LLM/repo mutations without valid ownership."""
        if not self.require_execution_lease or not hasattr(self._checkpoint_store, "claim_execution_lease"):
            return None, 0

        attempts = 1 + self.lease_claim_retries
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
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

    def _export_task_patch(self, env: Any, local_repo: str | None, base_commit: str | None) -> PatchExportResult:
        ref = base_commit or "HEAD"
        if hasattr(env, "export_patch_result") and callable(env.export_patch_result):
            return env.export_patch_result(base_ref=ref)
        if local_repo and (Path(local_repo) / ".git").exists():
            return export_git_patch(local_repo, base_ref=ref, include_untracked=True)
        if hasattr(env, "export_patch") and callable(env.export_patch):
            try:
                text = str(env.export_patch(base_ref=ref) if "base_ref" in env.export_patch.__code__.co_varnames else env.export_patch() or "")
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
        """P0 #2.1, #2.4, #2.5: Export & persist patch (+ optional verification) STRICTLY BEFORE TASK_FINISHED."""
        if lease_lost is not None and lease_lost.is_set():
            return {
                "ok": False,
                "exit_status": "LeaseLost",
                "reason": "execution_lease_lost_before_delivery",
                "error": "Worker lost PEL ownership before delivering artifacts.",
                "verified": False,
            }

        has_uploader = hasattr(self._checkpoint_store, "upload_artifact")
        if not has_uploader and self._patch_verifier is None:
            return {"ok": True}

        export_res = self._export_task_patch(env, local_repo, base_commit)
        if not export_res.ok:
            return {
                "ok": False,
                "exit_status": "PatchExportFailed",
                "reason": "patch_export_failed",
                "error": export_res.error,
                "verified": False,
            }

        effective_base = export_res.base_commit or base_commit or "HEAD"
        uploaded_sha = export_res.sha256
        is_verified = False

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
                    "error": f"Failed uploading changes.patch: {exc}",
                    "verified": False,
                }

        if self._patch_verifier is not None:
            try:
                ver_res = dict(self._patch_verifier(cmd, export_res) or {})
            except Exception as exc:
                ver_res = {"verified": False, "error": f"Verifier exception: {exc}", "exit_code": 1}

            ver_ok = bool(ver_res.get("verified", False))
            ver_payload = {
                "task_id": cmd.task_id,
                "base_commit": effective_base,
                "patch_sha256": uploaded_sha,
                "verified": ver_ok,
                "verify_command": ver_res.get("verify_command", ""),
                "pre_test_exit_code": ver_res.get("pre_test_exit_code"),
                "post_test_exit_code": ver_res.get("post_test_exit_code", ver_res.get("exit_code")),
                "error": ver_res.get("error", ""),
            }
            if has_uploader:
                try:
                    self._checkpoint_store.upload_artifact(
                        cmd.task_id,
                        "VERIFICATION_REPORT",
                        json.dumps(ver_payload, indent=2),
                        filename="verification.json",
                        verified=ver_ok,
                        base_commit=effective_base,
                        target_patch_sha256=uploaded_sha,
                    )
                except Exception as exc:
                    return {
                        "ok": False,
                        "exit_status": "ArtifactDeliveryFailed",
                        "reason": "verification_upload_failed",
                        "error": f"Failed uploading verification.json: {exc}",
                        "verified": False,
                    }
            if not ver_ok:
                return {
                    "ok": False,
                    "exit_status": "VerificationFailed",
                    "reason": "independent_verification_failed",
                    "error": str(ver_res.get("error") or "Independent patch verification failed."),
                    "artifact_sha256": uploaded_sha,
                    "verified": False,
                }
            is_verified = True

        if has_uploader and not export_res.is_empty:
            summary_md = (
                f"# Deliverable Summary — `{cmd.task_id}`\n\n"
                f"- **Base Commit**: `{effective_base}`\n"
                f"- **Patch SHA-256**: `{uploaded_sha}`\n"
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
        }

    def handle_command(
        self,
        cmd: TaskCommand,
        *,
        lease_lost: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Execute a single START, RESUME, or CANCEL TaskCommand statelessly with strict lease fencing."""
        if cmd.command_type == CommandType.CANCEL:
            logger.info("Received CANCEL for task %s", cmd.task_id)
            return {"exit_status": "Cancelled", "task_id": cmd.task_id}

        # P0 #2.3: Acquire execution lease BEFORE constructing model/env or executing any step!
        claimed_epoch, claimed_last_seq = self._acquire_execution_lease_strict(cmd.task_id)

        sink = self._build_event_sink(cmd.task_id)
        model = self._model_factory(cmd)
        fast_model = self._fast_model_factory(cmd) if self._fast_model_factory is not None else None
        env = self._env_factory(cmd)

        def _cancel_probe() -> bool:
            if lease_lost is not None and lease_lost.is_set():
                return True
            if hasattr(self._checkpoint_store, "send_heartbeat"):
                return bool(self._checkpoint_store.send_heartbeat(cmd.task_id))
            return False

        local_repo = cmd.repo_path if cmd.repo_path and Path(cmd.repo_path).is_dir() else None
        base_commit = self._capture_task_base_commit(env, local_repo)
        from patchcraft.guards.submission import SubmissionGuardConfig

        agent = PatchCraftAgent(
            model=model,
            fast_model=fast_model,
            env=env,
            event_sink=sink,
            checkpoint_store=self._checkpoint_store,
            cancellation_checker=_cancel_probe,
            pre_finalize_hook=lambda extra: self._deliver_artifacts_before_finish(
                cmd, env, local_repo, base_commit, extra, lease_lost
            ),
            execution_epoch=claimed_epoch,
            worker_id=self.consumer_name if claimed_epoch is not None else None,
            initial_seq_id=claimed_last_seq,
            task_id=cmd.task_id,
            trace_id=getattr(cmd, "trace_id", None),
            step_limit=cmd.limits.max_steps,
            cost_limit=cmd.limits.max_cost_usd,
            policy=cmd.policy,
            enable_repo_map=local_repo is not None,
            repo_root_for_map=local_repo,
            workspace_root_for_editor=local_repo,
            enable_edit_semantic_lint=True,
            submission_guard=SubmissionGuardConfig(enabled=local_repo is not None),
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

    def _owns_pel_message(self, stream_name: str, msg_id: Any) -> bool | None:
        """Verify via Redis XPENDING that `msg_id` is still owned by this consumer before renewing or ACKing.

        Returns:
          - True if PEL confirms this consumer owns `msg_id`
          - False if another consumer reclaimed it or it was already ACKed
          - None if the Redis client/mock does not expose `xpending_range`
        """
        if not hasattr(self._redis, "xpending_range"):
            return None
        try:
            entries = self._redis.xpending_range(
                stream_name,
                self.consumer_group,
                min=msg_id,
                max=msg_id,
                count=1,
            )
        except Exception as exc:
            logger.debug("XPENDING ownership probe failed for %s: %s", msg_id, exc)
            return None
        if not entries:
            return False
        first = entries[0]
        owner = first.get("consumer") if isinstance(first, dict) else getattr(first, "consumer", None)
        if isinstance(owner, bytes):
            owner = owner.decode("utf-8", errors="replace")
        return str(owner) == self.consumer_name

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
                owned = self._owns_pel_message(stream_name, msg_id)
                if owned is False:
                    logger.warning(
                        "Worker %s lost PEL ownership of %s (task %s); stopping renewal without reclaiming.",
                        self.consumer_name,
                        msg_id,
                        task_id,
                    )
                    lease_lost.set()
                    return
                try:
                    if hasattr(self._redis, "xclaim"):
                        self._redis.xclaim(
                            stream_name,
                            self.consumer_group,
                            self.consumer_name,
                            min_idle_time=0,
                            message_ids=[msg_id],
                        )
                except Exception as exc:
                    logger.debug("PEL XCLAIM lease refresh failed for %s: %s", msg_id, exc)
                try:
                    if hasattr(self._checkpoint_store, "send_heartbeat"):
                        self._checkpoint_store.send_heartbeat(task_id)
                except Exception:
                    pass

        t = threading.Thread(target=_renew, name=f"pel-lease-{task_id[:12]}", daemon=True)
        t.start()
        return stop_ev, t

    def _ack_if_still_owned(self, stream_name: str, msg_id: Any, lease_lost: threading.Event) -> bool:
        if lease_lost.is_set():
            return False
        owned = self._owns_pel_message(stream_name, msg_id)
        if owned is False:
            lease_lost.set()
            return False
        self._redis.xack(stream_name, self.consumer_group, msg_id)
        return True

    def _process_stream_entry(self, stream_name: str, msg_id: Any, fields: dict[Any, Any]) -> bool:
        raw_payload = fields.get("payload") or fields.get(b"payload")
        if isinstance(raw_payload, bytes):
            raw_payload = raw_payload.decode("utf-8", errors="replace")
        lease_stop: threading.Event | None = None
        lease_thread: threading.Thread | None = None
        lease_lost = threading.Event()
        try:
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
            self._ack_if_still_owned(stream_name, msg_id, lease_lost)
            return not lease_lost.is_set()
        except LeaseRejectedTerminalError as term_exc:
            logger.info("Skipping stale/terminal command %s (%s); acknowledging cleanly.", msg_id, term_exc)
            self._ack_if_still_owned(stream_name, msg_id, lease_lost)
            return False
        except LeaseAcquisitionTransientError as trans_exc:
            logger.warning(
                "Leaving command %s unacknowledged after transient lease failure (0 model calls): %s",
                msg_id,
                trans_exc,
            )
            return False
        except Exception as exc:
            if lease_lost.is_set() or self._owns_pel_message(stream_name, msg_id) is False:
                logger.warning(
                    "Worker %s lost ownership of %s during failure (%s); skipping DLQ & XACK.",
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
            self._ack_if_still_owned(stream_name, msg_id, lease_lost)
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

    def reclaim_stale_pending(self, *, min_idle_ms: int = 60_000, count: int = 5) -> int:
        """Reclaim orphaned PEL commands left behind by crashed worker pods via Redis XAUTOCLAIM (disabled when draining)."""
        if self.draining:
            return 0
        res = self._redis.xautoclaim(
            self.command_stream,
            self.consumer_group,
            self.consumer_name,
            min_idle_time=min_idle_ms,
            start_id="0-0",
            count=count,
        )
        messages = res[1] if isinstance(res, (tuple, list)) and len(res) >= 2 else []
        reclaimed = 0
        for msg_id, fields in messages:
            if self._process_stream_entry(self.command_stream, msg_id, fields):
                reclaimed += 1
        return reclaimed
