from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from patchcraft.eval.runner import EvalTask


def swebench_instance_to_eval_task(row: dict[str, Any]) -> EvalTask:
    """Convert a SWE-bench Lite / Verified / Multi-SWE-bench record into PatchCraft's EvalTask."""
    instance_id = str(row["instance_id"])
    repo = str(row.get("repo", ""))
    language = str(row.get("language", "python")).lower()
    if language not in {"python", "java"}:
        language = "java" if "java" in repo.lower() else "python"

    # Standard SWE-bench Docker image naming convention
    safe_id = instance_id.replace("__", "_1776_")
    default_image = f"swebench/sweb.eval.x86_64.{safe_id}:latest"
    docker_image = str(row.get("docker_image") or row.get("image_name") or default_image)

    problem = str(row.get("problem_statement", "")).strip()
    hints = str(row.get("hints_text", "")).strip()
    if hints:
        problem = f"{problem}\n\nHints:\n{hints}"

    verify_cmd = str(row.get("verify_command") or ("mvn test" if language == "java" else "pytest"))
    return EvalTask(
        instance_id=instance_id,
        language=language,  # type: ignore[arg-type]
        problem_statement=problem,
        docker_image=docker_image,
        repo_path=str(row.get("repo_path") or "/testbed"),
        verify_command=verify_cmd,
        metadata={
            "repo": repo,
            "base_commit": row.get("base_commit", ""),
            "version": row.get("version", ""),
        },
    )


def load_swebench_jsonl(path: Path | str) -> list[EvalTask]:
    """Load SWE-bench or Multi-SWE-bench records from a local JSONL file."""
    tasks: list[EvalTask] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            tasks.append(swebench_instance_to_eval_task(json.loads(line)))
    return tasks


def load_swebench_lite_from_hf(*, split: str = "test", limit: int | None = None) -> list[EvalTask]:
    """Load official `princeton-nlp/SWE-bench_Lite` directly via HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split=split)
    tasks: list[EvalTask] = []
    for row in ds:
        tasks.append(swebench_instance_to_eval_task(dict(row)))
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def select_stratified_subset(tasks: list[EvalTask], *, target_count: int = 30) -> list[EvalTask]:
    """Round-robin stratified selection across repositories for a balanced, low-cost eval subset."""
    if len(tasks) <= target_count:
        return list(tasks)

    by_repo: dict[str, list[EvalTask]] = defaultdict(list)
    for t in tasks:
        repo = str(t.metadata.get("repo") or t.language)
        by_repo[repo].append(t)

    selected: list[EvalTask] = []
    repo_names = sorted(by_repo.keys())
    idx = 0
    while len(selected) < target_count:
        progressed = False
        for repo in repo_names:
            bucket = by_repo[repo]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= target_count:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def export_swebench_predictions(
    predictions: list[dict[str, str]],
    output_path: Path | str,
    *,
    model_name_or_path: str = "patchcraft-v3-deepseek",
) -> Path:
    """Export predictions in official SWE-bench harness format (`preds.json`)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    formatted = [
        {
            "instance_id": p["instance_id"],
            "model_name_or_path": p.get("model_name_or_path") or model_name_or_path,
            "model_patch": p.get("model_patch", ""),
        }
        for p in predictions
    ]
    out.write_text(json.dumps(formatted, indent=2), encoding="utf-8")
    return out


def export_swebench_jsonl(
    predictions: list[dict[str, str]],
    output_path: Path | str,
    *,
    model_name_or_path: str = "patchcraft-v3-deepseek",
) -> Path:
    """Export predictions in official SWE-bench CLI JSONL format (`predictions.jsonl`)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "instance_id": p["instance_id"],
                "model_name_or_path": p.get("model_name_or_path") or model_name_or_path,
                "model_patch": p.get("model_patch", ""),
            },
            ensure_ascii=False,
        )
        for p in predictions
    ]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out
