from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.contracts.checkpoint import CheckpointState, TodoStatus
from patchcraft.contracts.events import AgentEvent, EventType


class TurnProfile(BaseModel):
    """Per-turn LLM token, cache-hit, and command telemetry."""

    turn_index: int
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_pct: float = 0.0
    command_preview: str = ""


class CacheBreakEvent(BaseModel):
    """Flags an unexpected drop in KV-Cache prefix hit rate between consecutive LLM turns."""

    turn_index: int
    prev_cache_hit_pct: float
    curr_cache_hit_pct: float
    drop_pp: float
    reason_hint: str


class TrajectoryReport(BaseModel):
    """Structured post-mortem forensic report for a PatchCraft CheckpointState or Event Log."""

    source_kind: str  # "checkpoint" | "event_log"
    task_id: str
    status: str = "UNKNOWN"
    total_steps: int = 0
    total_events: int = 0
    seq_monotonic_ok: bool = True
    seq_anomalies: list[str] = Field(default_factory=list)
    wall_duration_sec: float = 0.0
    hitl_wait_sec: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    overall_cache_hit_pct: float = 0.0
    cost_usd: float = 0.0
    externalized_count: int = 0
    externalized_chars_saved: int = 0
    compaction_count: int = 0
    compaction_tokens_saved: int = 0
    doom_loop_triggers: int = 0
    failed_tool_calls: int = 0
    todos_total: int = 0
    todos_done: int = 0
    event_counts: dict[str, int] = Field(default_factory=dict)
    turns: list[TurnProfile] = Field(default_factory=list)
    cache_breaks: list[CacheBreakEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def render_markdown(self) -> str:
        lines = [
            f"# PatchCraft Trajectory Forensic Report (`{self.task_id}`)",
            "",
            f"- **Source**: `{self.source_kind}` | **Status**: `{self.status}` | **Steps**: `{self.total_steps}`",
        ]
        if self.source_kind == "event_log":
            lines.append(
                f"- **Events**: `{self.total_events}` (Monotonic `seq_id`: `{'OK' if self.seq_monotonic_ok else 'ANOMALY'}`) | "
                f"**Wall Time**: `{self.wall_duration_sec:.2f}s` | **HITL Wait**: `{self.hitl_wait_sec:.2f}s`"
            )
        if self.prompt_tokens > 0 or self.cost_usd > 0:
            lines.append(
                f"- **Tokens**: prompt=`{self.prompt_tokens:,}`, cached=`{self.cached_tokens:,}` "
                f"(`{self.overall_cache_hit_pct:.1f}%` KV-Cache hit), completion=`{self.completion_tokens:,}` | "
                f"**Cost**: `${self.cost_usd:.6f}`"
            )
        lines.append(
            f"- **Context & Guards**: externalized=`{self.externalized_count}` (`{self.externalized_chars_saved:,}` chars saved), "
            f"compactions=`{self.compaction_count}` (`{self.compaction_tokens_saved:,}` tokens saved), "
            f"doom_loops=`{self.doom_loop_triggers}`, failed_tools=`{self.failed_tool_calls}`, "
            f"todos=`{self.todos_done}/{self.todos_total}`"
        )

        if self.cache_breaks:
            lines.extend(["", "## KV-Cache Break Alerts"])
            for br in self.cache_breaks:
                lines.append(
                    f"- Turn `{br.turn_index}`: cache hit dropped `{br.prev_cache_hit_pct:.1f}% -> {br.curr_cache_hit_pct:.1f}%` "
                    f"(`-{br.drop_pp:.1f} pp`) — {br.reason_hint}"
                )

        if self.turns:
            lines.extend(
                [
                    "",
                    "## Per-Turn Token & Cache Profile",
                    "| Turn | Prompt | Cached | Cache Hit | Completion | Command |",
                    "| :---: | :---: | :---: | :---: | :---: | :--- |",
                ]
            )
            for t in self.turns:
                cmd_safe = t.command_preview.replace("|", "\\|").replace("\n", " ")[:64]
                lines.append(
                    f"| {t.turn_index} | {t.prompt_tokens:,} | {t.cached_tokens:,} | "
                    f"{t.cache_hit_pct:.1f}% | {t.completion_tokens:,} | `{cmd_safe}` |"
                )

        if self.event_counts:
            lines.extend(["", "## Event Distribution"])
            for k, v in sorted(self.event_counts.items()):
                lines.append(f"- `{k}`: `{v}`")

        if self.warnings or self.seq_anomalies:
            lines.extend(["", "## Diagnostics & Warnings"])
            for item in [*self.seq_anomalies, *self.warnings]:
                lines.append(f"- {item}")

        return "\n".join(lines)


class TrajectoryAnalyzer:
    """Offline forensic profiler for PatchCraft CheckpointState snapshots and JsonlEventSink logs."""

    def __init__(self, *, cache_break_drop_pp: float = 40.0) -> None:
        self.cache_break_drop_pp = cache_break_drop_pp

    def analyze_checkpoint(self, state: CheckpointState) -> TrajectoryReport:
        turns: list[TurnProfile] = []
        cache_breaks: list[CacheBreakEvent] = []
        total_prompt = 0
        total_cached = 0
        total_completion = 0

        turn_idx = 0
        prev_hit_pct: float | None = None
        for msg in state.messages:
            if msg.get("role") != "assistant":
                continue
            turn_idx += 1
            extra = msg.get("extra") or {}
            resp = extra.get("response") or {}
            usage = resp.get("usage") or {}
            prompt = int(usage.get("prompt_tokens") or 0)
            completion = int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            cached = int(details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
            hit_pct = round((cached / prompt * 100.0), 1) if prompt > 0 else 0.0

            actions = extra.get("actions") or []
            cmd_preview = ""
            if actions and isinstance(actions[0], dict):
                cmd_preview = str(actions[0].get("command", "")).strip().splitlines()[0][:80]

            turns.append(
                TurnProfile(
                    turn_index=turn_idx,
                    prompt_tokens=prompt,
                    cached_tokens=cached,
                    completion_tokens=completion,
                    cache_hit_pct=hit_pct,
                    command_preview=cmd_preview,
                )
            )
            total_prompt += prompt
            total_cached += cached
            total_completion += completion

            if prev_hit_pct is not None and prompt > 0:
                drop = round(prev_hit_pct - hit_pct, 1)
                if prev_hit_pct >= 20.0 and (cached == 0 or drop >= self.cache_break_drop_pp):
                    hint = (
                        "Prefix cache invalidated mid-run (check dynamic system prompt edits or non-prefix compaction)."
                    )
                    cache_breaks.append(
                        CacheBreakEvent(
                            turn_index=turn_idx,
                            prev_cache_hit_pct=prev_hit_pct,
                            curr_cache_hit_pct=hit_pct,
                            drop_pp=drop,
                            reason_hint=hint,
                        )
                    )
            if prompt > 0:
                prev_hit_pct = hit_pct

        if total_prompt == 0 and state.metrics.prompt_tokens > 0:
            total_prompt = state.metrics.prompt_tokens
            total_cached = state.metrics.cached_tokens
            total_completion = state.metrics.completion_tokens

        overall_hit = round((total_cached / total_prompt * 100.0), 1) if total_prompt > 0 else 0.0
        todos_done = sum(1 for item in state.todo_items if item.status == TodoStatus.DONE)
        ext_chars = sum(ref.total_chars for ref in state.externalized_outputs.values())
        warnings: list[str] = []
        if state.metrics.doom_loop_triggers > 0:
            warnings.append(f"Doom loop triggered {state.metrics.doom_loop_triggers} time(s); inspect repeated commands.")
        if cache_breaks:
            warnings.append(f"Detected {len(cache_breaks)} KV-Cache prefix invalidation drop(s).")

        return TrajectoryReport(
            source_kind="checkpoint",
            task_id=state.task_id,
            status=state.status.value,
            total_steps=state.step_count,
            prompt_tokens=total_prompt,
            cached_tokens=total_cached,
            completion_tokens=total_completion,
            overall_cache_hit_pct=overall_hit,
            cost_usd=float(state.metrics.cost_usd),
            externalized_count=len(state.externalized_outputs),
            externalized_chars_saved=ext_chars,
            compaction_count=state.metrics.compaction_count,
            doom_loop_triggers=state.metrics.doom_loop_triggers,
            todos_total=len(state.todo_items),
            todos_done=todos_done,
            turns=turns,
            cache_breaks=cache_breaks,
            warnings=warnings,
        )

    def analyze_event_log(self, events: list[AgentEvent]) -> TrajectoryReport:
        if not events:
            return TrajectoryReport(source_kind="event_log", task_id="empty", status="EMPTY")

        task_id = events[0].task_id
        counts: dict[str, int] = {}
        seq_anomalies: list[str] = []
        prev_seq = 0
        max_step = 0
        ext_count = 0
        ext_chars_saved = 0
        compaction_count = 0
        compaction_tokens_saved = 0
        doom_triggers = 0
        failed_tools = 0
        todos_total = 0
        todos_done = 0
        status = "RUNNING"
        hitl_wait_sec = 0.0
        pending_approval_ts = None
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        cost_usd = 0.0

        for ev in events:
            counts[ev.event_type.value] = counts.get(ev.event_type.value, 0) + 1
            if prev_seq > 0:
                if ev.seq_id <= prev_seq:
                    seq_anomalies.append(f"Non-monotonic seq_id: {prev_seq} -> {ev.seq_id}")
                elif ev.seq_id > prev_seq + 1:
                    seq_anomalies.append(f"Sequence gap detected: {prev_seq} -> {ev.seq_id}")
            prev_seq = ev.seq_id
            max_step = max(max_step, ev.step_count)

            p = ev.payload or {}
            if ev.event_type == EventType.OUTPUT_EXTERNALIZED:
                ext_count += 1
                ext_chars_saved += int(p.get("chars_saved") or 0)
            elif ev.event_type == EventType.CONTEXT_COMPACTED:
                compaction_count += 1
                compaction_tokens_saved += int(p.get("tokens_saved") or 0)
            elif ev.event_type == EventType.DOOM_LOOP_DETECTED:
                doom_triggers += 1
            elif ev.event_type == EventType.TOOL_RESULT:
                rc = p.get("returncode")
                if isinstance(rc, int) and rc != 0:
                    failed_tools += 1
            elif ev.event_type == EventType.APPROVAL_REQUIRED:
                pending_approval_ts = ev.timestamp
                status = "WAITING_APPROVAL"
            elif ev.event_type == EventType.TASK_STARTED and p.get("mode") == "resume" and pending_approval_ts is not None:
                delta = (ev.timestamp - pending_approval_ts).total_seconds()
                if delta > 0:
                    hitl_wait_sec += delta
                pending_approval_ts = None
                status = "RUNNING"
            elif ev.event_type == EventType.METRIC_UPDATE and p.get("kind") == "todo_plan":
                todos_total = int(p.get("total_todos") or 0)
                todos_done = int(p.get("completed_todos") or 0)
            elif ev.event_type in (EventType.TASK_FINISHED, EventType.TASK_FAILED):
                status = "COMPLETED" if ev.event_type == EventType.TASK_FINISHED else "FAILED"
                metrics_obj = p.get("metrics") or {}
                if isinstance(metrics_obj, dict):
                    prompt_tokens = int(metrics_obj.get("prompt_tokens") or prompt_tokens)
                    cached_tokens = int(metrics_obj.get("cached_tokens") or cached_tokens)
                    completion_tokens = int(metrics_obj.get("completion_tokens") or completion_tokens)
                    cost_usd = float(metrics_obj.get("cost_usd") or cost_usd)

        wall_duration = max(0.0, (events[-1].timestamp - events[0].timestamp).total_seconds())
        overall_hit = round((cached_tokens / prompt_tokens * 100.0), 1) if prompt_tokens > 0 else 0.0
        warnings: list[str] = []
        if failed_tools >= 3:
            warnings.append(f"{failed_tools} tool calls exited non-zero.")
        if doom_triggers > 0:
            warnings.append(f"Doom loop fired {doom_triggers} time(s).")

        return TrajectoryReport(
            source_kind="event_log",
            task_id=task_id,
            status=status,
            total_steps=max_step,
            total_events=len(events),
            seq_monotonic_ok=len(seq_anomalies) == 0,
            seq_anomalies=seq_anomalies,
            wall_duration_sec=round(wall_duration, 3),
            hitl_wait_sec=round(hitl_wait_sec, 3),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            overall_cache_hit_pct=overall_hit,
            cost_usd=cost_usd,
            externalized_count=ext_count,
            externalized_chars_saved=ext_chars_saved,
            compaction_count=compaction_count,
            compaction_tokens_saved=compaction_tokens_saved,
            doom_loop_triggers=doom_triggers,
            failed_tool_calls=failed_tools,
            todos_total=todos_total,
            todos_done=todos_done,
            event_counts=counts,
            warnings=warnings,
        )

    def analyze_file(self, path: Path | str) -> TrajectoryReport:
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".jsonl", ".ndjson"):
            events = [AgentEvent.model_validate_json(line) for line in raw.splitlines() if line.strip()]
            return self.analyze_event_log(events)

        data: Any = json.loads(raw)
        if isinstance(data, list):
            events = [AgentEvent.model_validate(item) for item in data]
            return self.analyze_event_log(events)
        state = CheckpointState.model_validate(data)
        return self.analyze_checkpoint(state)
