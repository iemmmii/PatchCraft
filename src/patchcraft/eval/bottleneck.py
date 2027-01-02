from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.eval.trajectory import TrajectoryAnalyzer


class StepBottleneck(BaseModel):
    turn_index: int
    prompt_tokens: int
    cached_tokens: int
    uncached_prompt_tokens: int
    completion_tokens: int
    cache_hit_pct: float
    command_preview: str = ""


class BottleneckReport(BaseModel):
    task_id: str
    source_kind: str
    status: str
    total_steps: int = 0
    total_events: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    uncached_prompt_tokens: int = 0
    completion_tokens: int = 0
    overall_cache_hit_pct: float = 0.0
    cache_efficiency_grade: str = "N/A"
    cache_breaks: int = 0
    failed_tool_calls: int = 0
    doom_loop_triggers: int = 0
    cost_usd: float = 0.0
    estimated_cache_savings_usd: float = 0.0
    top_expensive_turns: list[StepBottleneck] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)

    def render_markdown(self) -> str:
        lines = [
            f"## PatchCraft Trajectory Bottleneck Profile: `{self.task_id}` (Grade **{self.cache_efficiency_grade}**)",
            (
                f"- **Status**: `{self.status}` | **Steps**: `{self.total_steps}` | "
                f"**KV-Cache Hit**: `{self.overall_cache_hit_pct:.1f}%` (`{self.cache_breaks}` breaks) | "
                f"**Cost**: `${self.cost_usd:.6f}` (saved `${self.estimated_cache_savings_usd:.6f}`)"
            ),
            (
                f"- **Token Split**: prompt=`{self.prompt_tokens:,}` (cached=`{self.cached_tokens:,}`, "
                f"uncached=`{self.uncached_prompt_tokens:,}`), completion=`{self.completion_tokens:,}` | "
                f"**Failed Tools**: `{self.failed_tool_calls}` | **Doom Loops**: `{self.doom_loop_triggers}`"
            ),
        ]
        if self.top_expensive_turns:
            lines.extend(
                [
                    "",
                    "### Top Expensive Turns (by Uncached + Completion Token Load)",
                    "| Turn | Uncached Prompt | Cached | Completion | Cache Hit | Command |",
                    "| :---: | :---: | :---: | :---: | :---: | :--- |",
                ]
            )
            for t in self.top_expensive_turns:
                cmd = t.command_preview.replace("|", "/").replace("\n", " ")[:60]
                lines.append(
                    f"| `#{t.turn_index}` | `{t.uncached_prompt_tokens:,}` | `{t.cached_tokens:,}` | "
                    f"`{t.completion_tokens:,}` | `{t.cache_hit_pct:.1f}%` | `{cmd}` |"
                )
        if self.recommendations:
            lines.append("")
            lines.append("### Actionable Optimization Recommendations")
            for rec in self.recommendations:
                lines.append(f"- {rec}")
        return "\n".join(lines)


class TrajectoryBottleneckAnalyzer:
    """Profiles any PatchCraft CheckpointState, JSONL event log, or CraftRuntime NDJSON export
    to surface per-turn uncached token hotspots, KV-Cache efficiency grades, and optimization hints."""

    @staticmethod
    def _grade_cache(prompt_tokens: int, hit_pct: float, cache_breaks: int) -> str:
        if prompt_tokens <= 0:
            return "N/A"
        effective = max(0.0, hit_pct - cache_breaks * 10.0)
        if effective >= 85.0:
            return "A"
        if effective >= 75.0:
            return "B"
        if effective >= 60.0:
            return "C"
        if effective >= 40.0:
            return "D"
        return "F"

    def analyze_file(self, artifact: Path | str, *, top_k: int = 5) -> BottleneckReport:
        traj = TrajectoryAnalyzer().analyze_file(artifact)
        uncached_total = max(0, traj.prompt_tokens - traj.cached_tokens)
        grade = self._grade_cache(traj.prompt_tokens, traj.overall_cache_hit_pct, len(traj.cache_breaks))
        est_saved = round((traj.cached_tokens / 1_000_000.0) * (0.28 - 0.028), 6)

        hot_turns: list[StepBottleneck] = []
        for t in traj.turns:
            uncached = max(0, t.prompt_tokens - t.cached_tokens)
            hot_turns.append(
                StepBottleneck(
                    turn_index=t.turn_index,
                    prompt_tokens=t.prompt_tokens,
                    cached_tokens=t.cached_tokens,
                    uncached_prompt_tokens=uncached,
                    completion_tokens=t.completion_tokens,
                    cache_hit_pct=t.cache_hit_pct,
                    command_preview=t.command_preview,
                )
            )
        hot_turns.sort(key=lambda x: (-(x.uncached_prompt_tokens + x.completion_tokens * 4), x.turn_index))
        top_turns = hot_turns[: max(1, int(top_k))]

        recs: list[str] = []
        if traj.cache_breaks:
            recs.append(
                f"Investigate {len(traj.cache_breaks)} KV-Cache prefix invalidation(s): keep system/repo_map prefix byte-identical across turns."
            )
        if traj.prompt_tokens > 0 and traj.overall_cache_hit_pct < 70.0:
            recs.append(
                f"KV-Cache hit is {traj.overall_cache_hit_pct:.1f}% (<70%): batch related reads or use `patchcraft-read-symbol` / `patchcraft-outline` to shrink uncached churn."
            )
        if traj.doom_loop_triggers > 0:
            recs.append(
                f"DoomLoopDetector fired {traj.doom_loop_triggers} time(s): inspect repeated commands or escalate via CostAwareModelRouter."
            )
        if traj.failed_tool_calls >= 3:
            recs.append(
                f"{traj.failed_tool_calls} non-zero tool calls detected: leverage `patchcraft-select-tests` and `patchcraft-apply-batch` to cut retry cycles."
            )
        if not recs:
            recs.append("Execution trajectory is well-optimized (zero cache breaks and clean tool execution).")

        return BottleneckReport(
            task_id=traj.task_id,
            source_kind=traj.source_kind,
            status=traj.status,
            total_steps=traj.total_steps,
            total_events=traj.total_events,
            prompt_tokens=traj.prompt_tokens,
            cached_tokens=traj.cached_tokens,
            uncached_prompt_tokens=uncached_total,
            completion_tokens=traj.completion_tokens,
            overall_cache_hit_pct=round(traj.overall_cache_hit_pct, 2),
            cache_efficiency_grade=grade,
            cache_breaks=len(traj.cache_breaks),
            failed_tool_calls=traj.failed_tool_calls,
            doom_loop_triggers=traj.doom_loop_triggers,
            cost_usd=round(traj.cost_usd, 6),
            estimated_cache_savings_usd=est_saved,
            top_expensive_turns=top_turns,
            recommendations=recs,
        )
