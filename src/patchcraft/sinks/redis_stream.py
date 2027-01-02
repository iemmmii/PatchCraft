from __future__ import annotations

from typing import Any

from patchcraft.contracts.events import AgentEvent


class RedisStreamEventSink:
    """Publishes immutable AgentEvent payloads to Redis Stream `agent:events:{task_id}` for CraftRuntime."""

    def __init__(
        self,
        redis_client: Any,
        *,
        stream_prefix: str = "agent:events",
        unified_stream_key: str | None = "agent:events",
        maxlen: int = 10_000,
        owns_client: bool = False,
    ) -> None:
        self._redis = redis_client
        self._stream_prefix = stream_prefix.rstrip(":")
        self._unified_stream_key = unified_stream_key
        self._maxlen = maxlen
        self._owns_client = owns_client

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        *,
        stream_prefix: str = "agent:events",
        unified_stream_key: str | None = "agent:events",
        maxlen: int = 10_000,
    ) -> RedisStreamEventSink:
        import redis

        client = redis.Redis.from_url(redis_url, decode_responses=True)
        return cls(
            client,
            stream_prefix=stream_prefix,
            unified_stream_key=unified_stream_key,
            maxlen=maxlen,
            owns_client=True,
        )

    def stream_key(self, task_id: str) -> str:
        return f"{self._stream_prefix}:{task_id}"

    def emit(self, event: AgentEvent) -> None:
        fields: dict[str, str] = {
            "task_id": event.task_id,
            "seq_id": str(event.seq_id),
            "event_type": event.event_type.value,
            "payload": event.model_dump_json(),
        }
        if event.execution_epoch is not None:
            fields["execution_epoch"] = str(event.execution_epoch)
        if event.worker_id:
            fields["worker_id"] = event.worker_id
        self._redis.xadd(
            self.stream_key(event.task_id),
            fields,
            maxlen=self._maxlen,
            approximate=True,
        )
        if self._unified_stream_key:
            self._redis.xadd(
                self._unified_stream_key,
                fields,
                maxlen=self._maxlen,
                approximate=True,
            )

    def flush(self) -> None:
        return None

    def close(self) -> None:
        if not self._owns_client:
            return
        close_fn = getattr(self._redis, "close", None)
        if callable(close_fn):
            close_fn()
