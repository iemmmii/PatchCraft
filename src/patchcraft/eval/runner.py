from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalTask(BaseModel):
    """Single reproducible benchmark task (SWE-bench Lite Python or Multi-SWE-bench Java)."""

    instance_id: str = Field(min_length=1)
    language: Literal["python", "java", "other"] = "python"
    problem_statement: str = Field(min_length=1)
    docker_image: str = "python:3.12-slim"
    repo_path: str = "/workspace"
    verify_command: str = "pytest"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    metadata: dict[str, Any] = Field(default_factory=dict)


class AblationProfile(BaseModel):
    """Feature-flag bundle defining one variant in an ablation study."""

    name: str = Field(min_length=1)
    description: str
    use_upstream_baseline: bool = False
    enable_output_externalization: bool = False
    enable_hierarchical_context: bool = False
    enable_repo_map: bool = False
    enable_doom_loop_detection: bool = False
    enable_subagent: bool = False
    enable_mcp_tool_search: bool = False

    def to_agent_config_overrides(self) -> dict[str, Any]:
        context_cfg: dict[str, Any] = (
            {
                "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
                "threshold": 0.65,
                "keep_recent_turns": 3,
            }
            if self.enable_hierarchical_context
            else {"context_class": "full"}
        )
        return {
            "enable_output_externalization": self.enable_output_externalization,
            "enable_repo_map": self.enable_repo_map,
            "enable_doom_loop_detection": self.enable_doom_loop_detection,
            "enable_subagent": self.enable_subagent,
            "enable_mcp_tool_search": self.enable_mcp_tool_search,
            "context": context_cfg,
        }


DEFAULT_ABLATION_PROFILES: list[AblationProfile] = [
    AblationProfile(
        name="v0_baseline",
        description="Upstream mini-swe-agent baseline (full history, no PatchCraft upgrades)",
        use_upstream_baseline=True,
    ),
    AblationProfile(
        name="v1_context",
        description="+ Output Externalization & KV-Cache Hierarchical Compaction",
        enable_output_externalization=True,
        enable_hierarchical_context=True,
    ),
    AblationProfile(
        name="v2_codebase_guard",
        description="+ PageRank RepoMap & Doom Loop Detector",
        enable_output_externalization=True,
        enable_hierarchical_context=True,
        enable_repo_map=True,
        enable_doom_loop_detection=True,
    ),
    AblationProfile(
        name="v3_full",
        description="+ Read-Only Exploration Subagent & MCP Dynamic Tool Search",
        enable_output_externalization=True,
        enable_hierarchical_context=True,
        enable_repo_map=True,
        enable_doom_loop_detection=True,
        enable_subagent=True,
        enable_mcp_tool_search=True,
    ),
]


class TaskEvalResult(BaseModel):
    profile_name: str
    instance_id: str
    language: str = "python"
    resolved: bool
    exit_status: str = "Submitted"
    steps: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    externalized_count: int = Field(default=0, ge=0)
    compaction_count: int = Field(default=0, ge=0)
    doom_loop_triggers: int = Field(default=0, ge=0)
    subagent_calls: int = Field(default=0, ge=0)
    error_message: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return min(1.0, self.cached_tokens / self.prompt_tokens)


class ProfileEvalSummary(BaseModel):
    profile_name: str
    description: str
    total_tasks: int
    resolved_tasks: int
    resolve_rate: float
    python_resolve_rate: float | None = None
    java_resolve_rate: float | None = None
    avg_steps: float
    avg_total_tokens: float
    avg_cache_hit_rate: float
    avg_cost_usd: float
    p50_duration_sec: float
    p95_duration_sec: float
    doom_loop_task_rate: float


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def summarize_profile(profile: AblationProfile, results: list[TaskEvalResult]) -> ProfileEvalSummary:
    n = len(results)
    if n == 0:
        return ProfileEvalSummary(
            profile_name=profile.name,
            description=profile.description,
            total_tasks=0,
            resolved_tasks=0,
            resolve_rate=0.0,
            avg_steps=0.0,
            avg_total_tokens=0.0,
            avg_cache_hit_rate=0.0,
            avg_cost_usd=0.0,
            p50_duration_sec=0.0,
            p95_duration_sec=0.0,
            doom_loop_task_rate=0.0,
        )

    resolved_count = sum(1 for r in results if r.resolved)
    py_results = [r for r in results if r.language == "python"]
    java_results = [r for r in results if r.language == "java"]
    durations = [r.duration_sec for r in results]

    return ProfileEvalSummary(
        profile_name=profile.name,
        description=profile.description,
        total_tasks=n,
        resolved_tasks=resolved_count,
        resolve_rate=round(resolved_count / n, 4),
        python_resolve_rate=round(sum(1 for r in py_results if r.resolved) / len(py_results), 4)
        if py_results
        else None,
        java_resolve_rate=round(sum(1 for r in java_results if r.resolved) / len(java_results), 4)
        if java_results
        else None,
        avg_steps=round(sum(r.steps for r in results) / n, 2),
        avg_total_tokens=round(sum(r.total_tokens for r in results) / n, 1),
        avg_cache_hit_rate=round(sum(r.cache_hit_rate for r in results) / n, 4),
        avg_cost_usd=round(sum(r.cost_usd for r in results) / n, 4),
        p50_duration_sec=round(_percentile(durations, 50), 2),
        p95_duration_sec=round(_percentile(durations, 95), 2),
        doom_loop_task_rate=round(sum(1 for r in results if r.doom_loop_triggers > 0) / n, 4),
    )


def render_ablation_markdown(summaries: list[ProfileEvalSummary]) -> str:
    """Render a resume/README-ready Markdown comparison table with deltas against the first (baseline) profile."""
    if not summaries:
        return "# PatchCraft Ablation Report\n\nNo results recorded.\n"

    baseline = summaries[0]
    lines = [
        "# PatchCraft Ablation Evaluation Report",
        "",
        "| Profile | Description | Resolve Rate | Δ Resolve | Avg Steps | Avg Tokens | Δ Tokens | Cache Hit | Avg Cost ($) | P95 Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        delta_res = (s.resolve_rate - baseline.resolve_rate) * 100.0
        delta_res_str = "—" if s.profile_name == baseline.profile_name else f"{delta_res:+.1f} pp"
        if s.profile_name == baseline.profile_name or baseline.avg_total_tokens <= 0:
            delta_tok_str = "—"
        else:
            delta_tok = (s.avg_total_tokens - baseline.avg_total_tokens) / baseline.avg_total_tokens * 100.0
            delta_tok_str = f"{delta_tok:+.1f}%"

        lines.append(
            f"| `{s.profile_name}` | {s.description} | "
            f"{s.resolved_tasks}/{s.total_tasks} ({s.resolve_rate * 100:.1f}%) | {delta_res_str} | "
            f"{s.avg_steps:.1f} | {s.avg_total_tokens:,.0f} | {delta_tok_str} | "
            f"{s.avg_cache_hit_rate * 100:.1f}% | ${s.avg_cost_usd:.4f} | {s.p95_duration_sec:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


TaskExecutor = Callable[[AblationProfile, EvalTask], TaskEvalResult]


class AblationEvalRunner:
    """Executes benchmark tasks across ablation profiles and persists JSON + Markdown reports."""

    def __init__(self, *, task_executor: TaskExecutor, max_workers: int = 1) -> None:
        self.task_executor = task_executor
        self.max_workers = max(1, max_workers)

    @staticmethod
    def load_tasks(path: Path | str) -> list[EvalTask]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return [EvalTask.model_validate(item) for item in raw]

    def _run_one(self, profile: AblationProfile, task: EvalTask) -> TaskEvalResult:
        started = time.perf_counter()
        try:
            result = self.task_executor(profile, task)
            if result.duration_sec <= 0.0:
                result.duration_sec = round(time.perf_counter() - started, 3)
            return result
        except Exception as exc:
            return TaskEvalResult(
                profile_name=profile.name,
                instance_id=task.instance_id,
                language=task.language,
                resolved=False,
                exit_status=type(exc).__name__,
                duration_sec=round(time.perf_counter() - started, 3),
                error_message=str(exc),
            )

    def run_study(
        self,
        *,
        tasks: list[EvalTask],
        profiles: list[AblationProfile] | None = None,
        output_dir: Path | str | None = None,
    ) -> tuple[list[ProfileEvalSummary], list[TaskEvalResult]]:
        active_profiles = profiles or DEFAULT_ABLATION_PROFILES
        all_results: list[TaskEvalResult] = []
        summaries: list[ProfileEvalSummary] = []

        for profile in active_profiles:
            profile_results: list[TaskEvalResult] = []
            if self.max_workers == 1 or len(tasks) <= 1:
                for task in tasks:
                    profile_results.append(self._run_one(profile, task))
            else:
                ordered: dict[int, TaskEvalResult] = {}
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks))) as pool:
                    fut_map = {pool.submit(self._run_one, profile, task): idx for idx, task in enumerate(tasks)}
                    for fut in as_completed(fut_map):
                        ordered[fut_map[fut]] = fut.result()
                profile_results = [ordered[i] for i in range(len(tasks))]

            all_results.extend(profile_results)
            summaries.append(summarize_profile(profile, profile_results))

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "results.json").write_text(
                json.dumps(
                    {
                        "summaries": [s.model_dump(mode="json") for s in summaries],
                        "results": [r.model_dump(mode="json") for r in all_results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (out_path / "ablation_report.md").write_text(
                render_ablation_markdown(summaries),
                encoding="utf-8",
            )

        return summaries, all_results
