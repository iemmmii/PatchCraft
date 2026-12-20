from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
        consumer_group: str = "patchcraft-workers",
        consumer_name: str = "worker-1",
        checkpoint_store: CheckpointStore | None = None,
        control_plane_url: str | None = None,
        internal_token: str | None = None,
        local_archive_dir: Path | str | None = None,
        model_factory: Callable[[TaskCommand], Any] | None = None,
        env_factory: Callable[[TaskCommand], Any] | None = None,
    ) -> None:
        self._redis = redis_client
        self.command_stream = command_stream
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name
        self.control_plane_url = control_plane_url
        self.local_archive_dir = Path(local_archive_dir) if local_archive_dir else None
        self._checkpoint_store = checkpoint_store or (
            HttpCheckpointStore(control_plane_url, internal_token=internal_token)
            if control_plane_url
            else LocalFileCheckpointStore(Path("runs/worker_checkpoints"))
        )
        self._model_factory = model_factory or self._default_model_factory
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
        env = self._env_factory(cmd)
        agent = PatchCraftAgent(
            model=model,
            env=env,
            event_sink=sink,
            checkpoint_store=self._checkpoint_store,
            task_id=cmd.task_id,
            step_limit=cmd.limits.max_steps,
            cost_limit=cmd.limits.max_cost_usd,
            policy=cmd.policy,
            system_template=DEFAULT_CLOUD_SYSTEM_TEMPLATE,
            instance_template=DEFAULT_CLOUD_INSTANCE_TEMPLATE,
            context={
                "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
                "threshold": 0.65,
                "keep_recent_turns": 3,
            },
        )

        try:
            if cmd.command_type == CommandType.START:
                return agent.run(cmd.problem_statement or "")
            if cmd.command_type == CommandType.RESUME:
                if not cmd.checkpoint_ref:
                    raise ValueError("RESUME command requires checkpoint_ref.")
                return agent.resume_from_checkpoint(
                    cmd.checkpoint_ref,
                    approval_decision=cmd.approval_decision,
                )
            raise ValueError(f"Unsupported command type: {cmd.command_type}")
        except Exception as exc:
            logger.exception("Worker failed processing task %s", cmd.task_id)
            agent.emit_event(EventType.TASK_FAILED, {"error": str(exc), "exit_status": type(exc).__name__})
            raise
        finally:
            sink.flush()
            sink.close()
            cleanup = getattr(env, "cleanup", None)
            if callable(cleanup):
                cleanup()

    def poll_once(self, *, block_ms: int = 1000, count: int = 1) -> int:
        """Consume up to `count` pending commands from Redis Stream, process, and XACK."""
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
                raw_payload = fields.get("payload") or fields.get(b"payload")
                if isinstance(raw_payload, bytes):
                    raw_payload = raw_payload.decode("utf-8")
                cmd = TaskCommand.model_validate_json(raw_payload)
                self.handle_command(cmd)
                self._redis.xack(stream_name, self.consumer_group, msg_id)
                processed += 1
        return processed
