from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from patchcraft.contracts.events import AgentEvent


class EventSink(Protocol):
    """Protocol for structured event sinks (local JSONL, Redis Stream, etc.)."""

    def emit(self, event: AgentEvent) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class NullEventSink:
    """No-op sink used when event streaming is disabled."""

    def emit(self, event: AgentEvent) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class InMemoryEventSink:
    """In-memory sink useful for unit tests and inspection."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    def emit(self, event: AgentEvent) -> None:
        self.events.append(event)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class CompositeEventSink:
    """Fan-out sink that forwards each event to multiple downstream sinks."""

    def __init__(self, sinks: Iterable[EventSink]) -> None:
        self._sinks: list[EventSink] = list(sinks)

    def emit(self, event: AgentEvent) -> None:
        for sink in self._sinks:
            sink.emit(event)

    def flush(self) -> None:
        for sink in self._sinks:
            sink.flush()

    def close(self) -> None:
        for sink in self._sinks:
            sink.close()
