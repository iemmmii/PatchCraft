from __future__ import annotations

import threading
from pathlib import Path

from patchcraft.contracts.events import AgentEvent


class JsonlEventSink:
    """Append-only, crash-safe local JSONL event sink (Stage 0/1 default)."""

    def __init__(self, path: Path | str, *, flush_each: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._flush_each = flush_each
        self._lock = threading.Lock()
        self._file = self.path.open("a", encoding="utf-8")

    def emit(self, event: AgentEvent) -> None:
        line = event.model_dump_json() + "\n"
        with self._lock:
            self._file.write(line)
            if self._flush_each:
                self._file.flush()

    def flush(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()
                self._file.close()

    def __enter__(self) -> JsonlEventSink:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def load_events(path: Path | str, *, after_seq_id: int = 0) -> list[AgentEvent]:
        """Load events from a JSONL file, optionally filtering for Last-Event-ID replay."""
        file_path = Path(path)
        if not file_path.exists():
            return []
        events: list[AgentEvent] = []
        with file_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                event = AgentEvent.model_validate_json(stripped)
                if event.seq_id > after_seq_id:
                    events.append(event)
        return events
