from __future__ import annotations

from pathlib import Path

from patchcraft.contracts import AgentEvent, EventType
from patchcraft.sinks import CompositeEventSink, InMemoryEventSink, JsonlEventSink


def test_jsonl_sink_write_and_incremental_replay(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    memory_sink = InMemoryEventSink()

    with JsonlEventSink(log_path) as jsonl_sink:
        sink = CompositeEventSink([jsonl_sink, memory_sink])
        for seq in range(1, 5):
            sink.emit(
                AgentEvent(
                    task_id="task_stream_1",
                    seq_id=seq,
                    step_count=seq,
                    event_type=EventType.THOUGHT,
                    payload={"step": seq},
                )
            )

    assert len(memory_sink.events) == 4
    all_events = JsonlEventSink.load_events(log_path)
    assert [e.seq_id for e in all_events] == [1, 2, 3, 4]

    # Simulate SSE Last-Event-ID=2 reconnect replay
    replayed = JsonlEventSink.load_events(log_path, after_seq_id=2)
    assert [e.seq_id for e in replayed] == [3, 4]
