from __future__ import annotations

import json
from pathlib import Path

from patchcraft.eval import (
    DEFAULT_ABLATION_PROFILES,
    AblationEvalRunner,
    AblationProfile,
    EvalTask,
    TaskEvalResult,
)

SAMPLE_TASKS_PATH = Path(__file__).resolve().parents[2] / "src" / "patchcraft" / "eval" / "sample_tasks.json"


def test_ablation_eval_runner_aggregates_metrics_and_writes_markdown_report(tmp_path: Path) -> None:
    tasks = AblationEvalRunner.load_tasks(SAMPLE_TASKS_PATH)
    assert len(tasks) == 2
    assert {t.language for t in tasks} == {"python", "java"}

    def fake_executor(profile: AblationProfile, task: EvalTask) -> TaskEvalResult:
        if profile.name == "v0_baseline":
            return TaskEvalResult(
                profile_name=profile.name,
                instance_id=task.instance_id,
                language=task.language,
                resolved=(task.language == "python"),
                steps=18,
                prompt_tokens=40000,
                completion_tokens=4000,
                cached_tokens=8000,
                cost_usd=0.25,
                duration_sec=45.0,
                doom_loop_triggers=1 if task.language == "java" else 0,
            )
        return TaskEvalResult(
            profile_name=profile.name,
            instance_id=task.instance_id,
            language=task.language,
            resolved=True,
            steps=10,
            prompt_tokens=20000,
            completion_tokens=2000,
            cached_tokens=14000,
            cost_usd=0.11,
            duration_sec=22.0,
            externalized_count=2,
            compaction_count=1,
            doom_loop_triggers=0,
            subagent_calls=1 if profile.enable_subagent else 0,
        )

    runner = AblationEvalRunner(task_executor=fake_executor, max_workers=2)
    out_dir = tmp_path / "ablation_out"
    summaries, all_results = runner.run_study(
        tasks=tasks,
        profiles=DEFAULT_ABLATION_PROFILES,
        output_dir=out_dir,
    )

    assert len(summaries) == 4
    assert len(all_results) == 8

    v0 = summaries[0]
    v3 = summaries[-1]
    assert v0.resolve_rate == 0.5
    assert v0.python_resolve_rate == 1.0
    assert v0.java_resolve_rate == 0.0
    assert v3.resolve_rate == 1.0
    assert v3.avg_total_tokens < v0.avg_total_tokens
    assert v3.avg_cache_hit_rate > v0.avg_cache_hit_rate

    report_md = (out_dir / "ablation_report.md").read_text(encoding="utf-8")
    assert "`v0_baseline`" in report_md
    assert "`v3_full`" in report_md
    assert "+50.0 pp" in report_md
    assert "-50.0%" in report_md

    raw_json = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert len(raw_json["summaries"]) == 4
    assert len(raw_json["results"]) == 8
