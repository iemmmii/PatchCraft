"""Standard SWE-bench / SWE-bench Lite Dataset Adapter & Multi-Repository Evaluation Runner.

Provides:
1. Dataset converters (`swebench_instance_to_eval_task`, `load_swebench_jsonl`,
   `load_swebench_lite_from_hf`, `select_stratified_subset`) and official prediction
   exporters (`export_swebench_predictions`, `export_swebench_jsonl`).
2. Local git-worktree multi-profile ablation runner (`SweBenchLiteRunner` +
   `load_swebench_instances`) executing side-by-side `v0_baseline` (upstream `mini-swe-agent`)
   vs `v3_full` (`PatchCraftAgent`), evaluating strictly against `test_patch` via
   `HoldoutPatchVerifier`, and exporting official `predictions_<profile>.jsonl`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from minisweagent.agents.default import DefaultAgent
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.worktree import GitWorktreeManager
from patchcraft.eval.runner import EvalTask
from patchcraft.eval.verifier import HoldoutPatchVerifier
from patchcraft.guards.patch_security import PatchSecurityScanner
from patchcraft.guards.submission import SubmissionGuardConfig


def swebench_instance_to_eval_task(row: dict[str, Any]) -> EvalTask:
    """Convert a SWE-bench Lite / Verified / Multi-SWE-bench record into PatchCraft's EvalTask."""
    instance_id = str(row["instance_id"])
    repo = str(row.get("repo", ""))
    language = str(row.get("language", "python")).lower()
    if language not in {"python", "java"}:
        language = "java" if "java" in repo.lower() else "python"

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
    """Load SWE-bench or Multi-SWE-bench records from a local JSONL file as EvalTask objects."""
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


def _parse_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in text.splitlines() if x.strip()]
    return [str(raw).strip()]


class SweBenchInstance(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    test_patch: str = ""
    fail_to_pass: list[str] = Field(default_factory=list)
    pass_to_pass: list[str] = Field(default_factory=list)
    hints_text: str = ""
    verify_command: str = ""
    local_repo_path: str | None = None

    @classmethod
    def from_raw_record(cls, data: dict[str, Any]) -> SweBenchInstance:
        return cls(
            instance_id=str(data["instance_id"]),
            repo=str(data.get("repo", "")),
            base_commit=str(data.get("base_commit", "HEAD")),
            problem_statement=str(data["problem_statement"]),
            test_patch=str(data.get("test_patch") or ""),
            fail_to_pass=_parse_str_list(data.get("FAIL_TO_PASS") or data.get("fail_to_pass")),
            pass_to_pass=_parse_str_list(data.get("PASS_TO_PASS") or data.get("pass_to_pass")),
            hints_text=str(data.get("hints_text") or ""),
            verify_command=str(data.get("verify_command") or ""),
            local_repo_path=str(data["local_repo_path"]) if data.get("local_repo_path") else None,
        )


class SweBenchInstanceResult(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    profile: str
    model_name: str
    exit_status: str
    resolved: bool
    steps: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_pct: float = 0.0
    cost_usd: float = 0.0
    wall_time_sec: float = 0.0
    diff_lines: int = 0
    disallowed_test_edits: list[str] = Field(default_factory=list)
    security_clean: bool = True
    failure_category: str = ""
    model_patch: str = ""
    error: str = ""


class SweBenchProfileSummary(BaseModel):
    profile: str
    total_instances: int
    resolved_count: int
    resolve_rate_pct: float
    avg_steps: float
    avg_cache_hit_pct: float
    total_cost_usd: float
    avg_wall_time_sec: float
    avg_diff_lines: float


class SweBenchRunSummary(BaseModel):
    dataset_name: str
    timestamp: str
    model_name: str
    profiles: list[str]
    total_instances: int
    profile_summaries: list[SweBenchProfileSummary]
    results: list[SweBenchInstanceResult]

    def to_markdown(self) -> str:
        lines = [
            f"# PatchCraft SWE-bench Evaluation Report — `{self.dataset_name}`",
            "",
            f"- **Measured At**: `{self.timestamp}` | **Model**: `{self.model_name}` | **Instances**: `{self.total_instances}`",
            "",
            "## Profile Comparison",
            "| Profile | Resolved | Resolve Rate | Avg Steps | Avg KV-Cache Hit | Avg Diff Lines | Total Cost ($) | Avg Wall (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in self.profile_summaries:
            lines.append(
                f"| `{s.profile}` | {s.resolved_count}/{s.total_instances} | **{s.resolve_rate_pct:.1f}%** | "
                f"{s.avg_steps:.1f} | {s.avg_cache_hit_pct:.1f}% | {s.avg_diff_lines:.1f} | "
                f"${s.total_cost_usd:.4f} | {s.avg_wall_time_sec:.2f} |"
            )
        lines.extend(
            [
                "",
                "## Per-Instance Breakdown",
                "| Instance | Profile | Status | Resolved | Failure Category | Steps | Cache Hit | Diff Lines | Security | Wall (s) |",
                "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in self.results:
            sec = "CLEAN" if r.security_clean else "ALERT"
            fcat = r.failure_category or "-"
            lines.append(
                f"| `{r.instance_id}` | `{r.profile}` | `{r.exit_status}` | **{'PASS' if r.resolved else 'FAIL'}** | "
                f"`{fcat}` | {r.steps} | {r.cache_hit_pct:.1f}% | {r.diff_lines} | `{sec}` | {r.wall_time_sec:.2f} |"
            )
        lines.append("")
        return "\n".join(lines)


def load_swebench_instances(dataset_path: Path | str, *, limit: int | None = None) -> list[SweBenchInstance]:
    """Load full SWE-bench / SWE-bench Lite records (including `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`)."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"SWE-bench dataset file not found: {path}")
    instances: list[SweBenchInstance] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        instances.append(SweBenchInstance.from_raw_record(json.loads(line)))
        if limit is not None and len(instances) >= limit:
            break
    return instances


def write_swebench_predictions(
    results: list[SweBenchInstanceResult],
    output_path: Path | str,
    *,
    profile: str | None = None,
) -> int:
    """Export SweBenchInstanceResult rows to official `predictions.jsonl`."""
    filtered = [r for r in results if profile is None or r.profile == profile]
    export_swebench_jsonl(
        [
            {
                "instance_id": r.instance_id,
                "model_name_or_path": f"patchcraft-{r.profile}-{r.model_name}",
                "model_patch": r.model_patch,
            }
            for r in filtered
        ],
        output_path,
    )
    return len(filtered)


class SweBenchLiteRunner:
    """Executes SWE-bench Lite instances across `v0_baseline` and `v3_full` in isolated Git worktrees."""

    def __init__(
        self,
        *,
        repo_cache_dir: Path | str | None = None,
        step_limit: int = 18,
        cost_limit: float = 0.50,
        command_timeout_sec: int = 60,
        verify_timeout_sec: int = 90,
        disallow_test_edits: bool = True,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        self.repo_cache_dir = Path(repo_cache_dir) if repo_cache_dir else None
        self.step_limit = step_limit
        self.cost_limit = cost_limit
        self.command_timeout_sec = command_timeout_sec
        self.verify_timeout_sec = verify_timeout_sec
        self.disallow_test_edits = disallow_test_edits
        self.env_overrides = dict(env_overrides or {})

    def resolve_repo_dir(self, instance: SweBenchInstance) -> Path:
        if instance.local_repo_path:
            p = Path(instance.local_repo_path).resolve()
            if not (p / ".git").exists():
                raise FileNotFoundError(f"local_repo_path is not a git repo: {p}")
            return p
        if self.repo_cache_dir is not None:
            safe_name = instance.repo.replace("/", "__")
            candidate = (self.repo_cache_dir / safe_name).resolve()
            if (candidate / ".git").exists():
                return candidate
        raise FileNotFoundError(
            f"Cannot locate local git mirror for repo '{instance.repo}' (instance {instance.instance_id}). "
            "Pass local_repo_path in dataset or pre-clone into repo_cache_dir."
        )

    def _build_verify_command(self, instance: SweBenchInstance, worktree_path: Path) -> str:
        if instance.verify_command.strip():
            return instance.verify_command.strip()
        py_bin = f'"{sys.executable}"'
        targets = [*instance.fail_to_pass, *instance.pass_to_pass]
        if targets:
            uniq = list(dict.fromkeys(targets))
            quoted = " ".join(f'"{t}"' for t in uniq)
            return f"{py_bin} -m pytest -q {quoted}"
        if (worktree_path / "pytest.ini").is_file() or (worktree_path / "tests").is_dir():
            return f"{py_bin} -m pytest -q"
        return f"{py_bin} -m unittest discover -q"

    def _extract_token_stats(self, agent: Any) -> tuple[int, int, int, float, float]:
        prompt_t = 0
        cached_t = 0
        comp_t = 0
        cost = float(getattr(agent, "cost", 0.0) or 0.0)
        for msg in getattr(agent, "messages", []):
            extra = msg.get("extra") if isinstance(msg, dict) else None
            if not isinstance(extra, dict):
                continue
            usage = extra.get("usage")
            if not isinstance(usage, dict):
                resp = extra.get("response")
                if isinstance(resp, dict):
                    usage = resp.get("usage")
            if not isinstance(usage, dict):
                continue
            prompt_t += int(usage.get("prompt_tokens") or 0)
            comp_t += int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            cached_t += int(
                usage.get("prompt_cache_hit_tokens")
                or (details.get("cached_tokens") if isinstance(details, dict) else 0)
                or 0
            )
        hit_pct = round((cached_t / prompt_t) * 100.0, 1) if prompt_t > 0 else 0.0
        return prompt_t, cached_t, comp_t, hit_pct, round(cost, 6)

    def run_instance(
        self,
        instance: SweBenchInstance,
        *,
        profile: str,
        model_factory: Callable[[str, SweBenchInstance], Any],
        model_name: str = "unknown",
    ) -> SweBenchInstanceResult:
        started = time.perf_counter()
        repo_dir = self.resolve_repo_dir(instance)
        scripts_dir = str(Path(sys.executable).resolve().parent)
        merged_env = {
            "PATH": f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            **self.env_overrides,
        }

        with tempfile.TemporaryDirectory(prefix=f"pc_swebench_{profile}_") as tmp_dir:
            tmp = Path(tmp_dir)
            wt_mgr = GitWorktreeManager(repo_dir, worktree_base_dir=tmp / "wt")
            safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in instance.instance_id)[:40]

            with wt_mgr.session(f"{profile}_{safe_id}", base_ref=instance.base_commit) as wt:
                wt_env = dict(merged_env)
                src_dir = wt.worktree_path / "src"
                py_entries = [str(src_dir)] if src_dir.is_dir() else []
                py_entries.append(str(wt.worktree_path))
                if wt_env.get("PYTHONPATH"):
                    py_entries.append(wt_env["PYTHONPATH"])
                elif os.environ.get("PYTHONPATH"):
                    py_entries.append(os.environ["PYTHONPATH"])
                wt_env["PYTHONPATH"] = os.pathsep.join(py_entries)

                exec_env = LocalWorkspaceEnvironment(
                    cwd=str(wt.worktree_path),
                    timeout=self.command_timeout_sec,
                    env=wt_env,
                )
                model = model_factory(profile, instance)
                prompt_text = instance.problem_statement
                if instance.hints_text.strip():
                    prompt_text += f"\n\n<hints>\n{instance.hints_text.strip()}\n</hints>"

                if profile == "v0_baseline":
                    agent: Any = DefaultAgent(
                        model=model,
                        env=exec_env,
                        step_limit=self.step_limit,
                        cost_limit=self.cost_limit,
                        system_template=(
                            "You are a software engineering agent already inside the repository root directory "
                            "(run commands directly in `.` — do NOT run `cd /repo` or `find /`). "
                            "Diagnose and fix the issue cleanly WITHOUT modifying any test files. "
                            "Run relevant pytest tests to verify, then submit with standalone:\n"
                            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                        ),
                        instance_template="{{ task }}",
                        context={"context_class": "full"},
                    )
                else:
                    from patchcraft.agents.patchcraft_agent import PatchCraftAgent
                    from patchcraft.context.budget_monitor import ContextBudgetConfig

                    agent = PatchCraftAgent(
                        model=model,
                        env=exec_env,
                        task_id=f"{profile}_{safe_id}",
                        step_limit=self.step_limit,
                        cost_limit=self.cost_limit,
                        enable_repo_map=True,
                        repo_root_for_map=str(wt.worktree_path),
                        workspace_root_for_editor=str(wt.worktree_path),
                        enable_edit_semantic_lint=True,
                        budget_monitor=ContextBudgetConfig(
                            warn_step_ratio=0.65,
                            critical_ratio=0.85,
                        ),
                        submission_guard=SubmissionGuardConfig(
                            enabled=True,
                            disallow_test_edits=self.disallow_test_edits,
                            check_python_syntax=True,
                        ),
                        system_template=(
                            "You are PatchCraft, an autonomous software engineering agent already inside the repository root directory "
                            "(run commands directly in `.` — do NOT run `cd /repo` or `find /`). "
                            "Be concise and decisive: inspect the target symbol/file, check edge cases in nearby code/tests, "
                            "apply a minimal clean fix WITHOUT modifying test files, run the relevant pytest file once to verify, "
                            "and immediately submit with standalone:\n"
                            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"
                            "Standalone single-line built-in helpers (do NOT chain with `&&` or `;`): "
                            "`patchcraft-read-symbol <symbol>`, `patchcraft-grep <pattern>`, "
                            '`patchcraft-edit {"path": "...", "old_str": "...", "new_str": "..."}`, '
                            "`patchcraft-lint <path>`, `patchcraft-review`."
                        ),
                        instance_template="{{ task }}",
                        context={
                            "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
                            "threshold": 0.65,
                            "keep_recent_turns": 4,
                        },
                    )

                try:
                    run_res = agent.run(prompt_text)
                    exit_status = str(run_res.get("exit_status") or "Unknown")
                    run_error = ""
                except Exception as run_exc:
                    exit_status = type(run_exc).__name__
                    run_error = str(run_exc)[:400]
                model_patch = wt_mgr.export_patch(wt.worktree_path)
                steps = int(getattr(agent, "n_calls", 0) or 0)
                prompt_t, cached_t, comp_t, hit_pct, cost = self._extract_token_stats(agent)
                verify_cmd = self._build_verify_command(instance, wt.worktree_path)

            verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt")
            verification = verifier.verify(
                repo_dir,
                model_patch,
                verify_command=verify_cmd,
                base_ref=instance.base_commit,
                holdout_test_patch=instance.test_patch or None,
                disallow_test_edits=self.disallow_test_edits,
                timeout_sec=self.verify_timeout_sec,
                env=merged_env,
                task_id=f"verify_{safe_id}",
            )
            sec = PatchSecurityScanner().scan_diff(model_patch)

        wall = round(time.perf_counter() - started, 3)
        combined_err = run_error or (verification.error or "")
        failure_cat = ""
        if not verification.resolved:
            err_low = f"{exit_status} {combined_err}".lower()
            if "context" in err_low or "maximum context length" in err_low or "badrequest" in err_low:
                failure_cat = "context_overflow"
            elif "limits" in err_low or (exit_status != "Submitted" and steps >= self.step_limit):
                failure_cat = "step_limit"
            elif not model_patch.strip():
                failure_cat = "empty_patch"
            elif verification.disallowed_test_edits:
                failure_cat = "test_tampering"
            elif "timeout" in err_low:
                failure_cat = "timeout"
            else:
                failure_cat = "test_regression_or_wrong_fix"
        return SweBenchInstanceResult(
            instance_id=instance.instance_id,
            repo=instance.repo,
            base_commit=instance.base_commit,
            profile=profile,
            model_name=model_name,
            exit_status=exit_status,
            resolved=verification.resolved,
            steps=steps,
            prompt_tokens=prompt_t,
            cached_tokens=cached_t,
            completion_tokens=comp_t,
            cache_hit_pct=hit_pct,
            cost_usd=cost,
            wall_time_sec=wall,
            diff_lines=verification.total_churn,
            disallowed_test_edits=list(verification.disallowed_test_edits),
            security_clean=sec.clean,
            failure_category=failure_cat,
            model_patch=model_patch,
            error=combined_err,
        )

    def run_dataset(
        self,
        instances: list[SweBenchInstance],
        *,
        profiles: list[str],
        model_factory: Callable[[str, SweBenchInstance], Any],
        model_name: str = "deepseek/deepseek-chat",
        dataset_name: str = "swebench-lite",
        output_dir: Path | str | None = None,
    ) -> SweBenchRunSummary:
        results: list[SweBenchInstanceResult] = []
        for profile in profiles:
            for inst in instances:
                print(f"[SWE-bench] START {profile} :: {inst.instance_id}", flush=True)
                res = self.run_instance(
                    inst,
                    profile=profile,
                    model_factory=model_factory,
                    model_name=model_name,
                )
                print(
                    f"[SWE-bench] DONE  {profile} :: {inst.instance_id} | resolved={res.resolved} "
                    f"steps={res.steps} cache={res.cache_hit_pct}% churn={res.diff_lines} wall={res.wall_time_sec}s",
                    flush=True,
                )
                results.append(res)

        summaries: list[SweBenchProfileSummary] = []
        for profile in profiles:
            p_res = [r for r in results if r.profile == profile]
            n = len(p_res)
            resolved_cnt = sum(1 for r in p_res if r.resolved)
            summaries.append(
                SweBenchProfileSummary(
                    profile=profile,
                    total_instances=n,
                    resolved_count=resolved_cnt,
                    resolve_rate_pct=round((resolved_cnt / n) * 100.0, 1) if n else 0.0,
                    avg_steps=round(sum(r.steps for r in p_res) / n, 2) if n else 0.0,
                    avg_cache_hit_pct=round(sum(r.cache_hit_pct for r in p_res) / n, 1) if n else 0.0,
                    total_cost_usd=round(sum(r.cost_usd for r in p_res), 6),
                    avg_wall_time_sec=round(sum(r.wall_time_sec for r in p_res) / n, 2) if n else 0.0,
                    avg_diff_lines=round(sum(r.diff_lines for r in p_res) / n, 1) if n else 0.0,
                )
            )

        summary = SweBenchRunSummary(
            dataset_name=dataset_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_name=model_name,
            profiles=list(profiles),
            total_instances=len(instances),
            profile_summaries=summaries,
            results=results,
        )

        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
            (out / "report.md").write_text(summary.to_markdown(), encoding="utf-8")
            for profile in profiles:
                write_swebench_predictions(results, out / f"predictions_{profile}.jsonl", profile=profile)
        return summary
