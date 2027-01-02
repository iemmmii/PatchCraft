from __future__ import annotations

import logging
import os
import socket
import threading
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
        local_archive_dir: Path | str | None = None,
        model_factory: Callable[[TaskCommand], Any] | None = None,
        fast_model_factory: Callable[[TaskCommand], Any] | None = None,
        env_factory: Callable[[TaskCommand], Any] | None = None,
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

    def handle_command(self, cmd: TaskCommand) -> dict[str, Any]:
        """Execute a single START, RESUME, or CANCEL TaskCommand statelessly."""
        sink = self._build_event_sink(cmd.task_id)
        if cmd.command_type == CommandType.CANCEL:
            logger.info("Received CANCEL for task %s", cmd.task_id)
            return {"exit_status": "Cancelled", "task_id": cmd.task_id}

        model = self._model_factory(cmd)
        fast_model = self._fast_model_factory(cmd) if self._fast_model_factory is not None else None
        env = self._env_factory(cmd)
        if hasattr(self._checkpoint_store, "claim_execution_lease") and self.control_plane_url:
            try:
                self._checkpoint_store.claim_execution_lease(cmd.task_id, self.consumer_name)
            except Exception as exc:
                logger.warning("Failed claiming execution epoch for %s: %s", cmd.task_id, exc)
        cancel_probe = (
            (lambda tid=cmd.task_id: self._checkpoint_store.send_heartbeat(tid))
            if hasattr(self._checkpoint_store, "send_heartbeat")
            else None
        )
        local_repo = cmd.repo_path if cmd.repo_path and Path(cmd.repo_path).is_dir() else None
        from patchcraft.guards.submission import SubmissionGuardConfig

        agent = PatchCraftAgent(
            model=model,
            fast_model=fast_model,
            env=env,
            event_sink=sink,
            checkpoint_store=self._checkpoint_store,
            cancellation_checker=cancel_probe,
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
                result = agent.run(cmd.problem_statement or "")
            elif cmd.command_type == CommandType.RESUME:
                if not cmd.checkpoint_ref:
                    raise ValueError("RESUME command requires checkpoint_ref.")
                result = agent.resume_from_checkpoint(
                    cmd.checkpoint_ref,
                    approval_decision=cmd.approval_decision,
                )
            else:
                raise ValueError(f"Unsupported command type: {cmd.command_type}")

            if result.get("exit_status") == "Submitted" and hasattr(self._checkpoint_store, "upload_artifact"):
                self._upload_task_deliverables(cmd, env, local_repo)
            return result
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

    def _upload_task_deliverables(self, cmd: TaskCommand, env: Any, local_repo: str | None) -> None:
        patch_text = ""
        if hasattr(env, "export_patch") and callable(env.export_patch):
            try:
                patch_text = str(env.export_patch() or "")
            except Exception:
                patch_text = ""
        elif local_repo and (Path(local_repo) / ".git").exists():
            import subprocess

            res = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=local_repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode == 0:
                patch_text = res.stdout
        if patch_text.strip():
            self._checkpoint_store.upload_artifact(
                cmd.task_id,
                "PATCH",
                patch_text,
                filename="changes.patch",
                verified=True,
            )

    def _start_pel_lease_renewer(
        self,
        stream_name: str,
        msg_id: Any,
        task_id: str,
    ) -> tuple[threading.Event, threading.Thread]:
        stop_ev = threading.Event()
        interval = self.lease_renew_interval_s

        def _renew() -> None:
            while not stop_ev.wait(interval):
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

    def _process_stream_entry(self, stream_name: str, msg_id: Any, fields: dict[Any, Any]) -> bool:
        raw_payload = fields.get("payload") or fields.get(b"payload")
        if isinstance(raw_payload, bytes):
            raw_payload = raw_payload.decode("utf-8", errors="replace")
        lease_stop: threading.Event | None = None
        lease_thread: threading.Thread | None = None
        try:
            if not raw_payload:
                raise ValueError(f"Missing 'payload' field in command entry {msg_id}")
            cmd = TaskCommand.model_validate_json(str(raw_payload))
            lease_stop, lease_thread = self._start_pel_lease_renewer(stream_name, msg_id, cmd.task_id)
            self.handle_command(cmd)
            self._redis.xack(stream_name, self.consumer_group, msg_id)
            return True
        except Exception as exc:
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
            self._redis.xack(stream_name, self.consumer_group, msg_id)
            return False
        finally:
            if lease_stop is not None:
                lease_stop.set()
            if lease_thread is not None and lease_thread.is_alive():
                lease_thread.join(timeout=1.0)

    def send_fleet_heartbeat(self, *, timeout_sec: float = 5.0) -> dict[str, Any]:
        """Register/refresh this worker node in CraftRuntime V13 Worker Registry and sync remote drain state."""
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
        """Consume up to `count` pending commands from Redis Stream, pausing cleanly when drained."""
        if self.draining:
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
        """Reclaim orphaned PEL commands left behind by crashed worker pods via Redis XAUTOCLAIM."""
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
