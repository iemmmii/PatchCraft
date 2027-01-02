"""Live DeepSeek Real Open-Source Repository SWE-bench Ablation (`v0_baseline` vs `v3_full`).

Clones real upstream `pallets/click` (https://github.com/pallets/click.git), extracts
3 genuine historical bug-fix commits (`base_commit = fix~1`) along with their real upstream
regression `test_patch` diffs (`git diff fix~1 fix -- tests/...`), runs `SweBenchLiteRunner`
head-to-head comparing:
  - `v0_baseline`: upstream `mini-swe-agent` v3.1.0 (`DefaultAgent`)
  - `v3_full`: `PatchCraftAgent` (Tree-sitter RepoMap + StructuredFileEditor + Edit-Time Semantic Lint + Hierarchical Compaction + SubmissionGuard)

Evaluates every produced patch cleanly in a fresh isolated Git worktree against the REAL
upstream regression test patch (zero test edits allowed) and exports official SWE-bench
`predictions_v0_baseline.jsonl` & `predictions_v3_full.jsonl` + Leaderboard-ready `results.json`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "2")

import dotenv
import litellm

from minisweagent.models.litellm_model import LitellmModel
from patchcraft.eval.swebench_adapter import SweBenchInstance, SweBenchLiteRunner


class _FastFailLitellmModel(LitellmModel):
    """Prevents upstream tenacity retry from stalling 5+ min on non-retryable 400 BadRequestError (context overflow)
    and logs concise per-step progress for long real-repo SWE-bench evaluations."""

    abort_exceptions = [
        *LitellmModel.abort_exceptions,
        litellm.exceptions.BadRequestError,
        litellm.exceptions.Timeout,
        litellm.exceptions.APIConnectionError,
    ]

    def query(self, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        print(f"    [step msgs={len(messages)} chars={total_chars}]", flush=True)
        resp = super().query(messages, **kwargs)
        acts = [str(a.get("command", ""))[:70].replace("\n", " ") for a in resp.get("extra", {}).get("actions", [])]
        print(f"    -> actions={acts}", flush=True)
        return resp


REAL_CLICK_INSTANCES: list[dict[str, str]] = [
    {
        "instance_id": "pallets__click-pr3805",
        "fix_commit": "f58ca3e81424a35626c8a475eb59ab95589008ce",
        "test_file": "tests/test_utils/test_sentinel.py",
        "problem_statement": (
            "In `pallets/click`, `copy.copy()`, `copy.deepcopy()`, and `pickle.dumps()`/`pickle.loads()` "
            "fail or break singleton identity on `Sentinel` enum members (such as `UNSET` / `FLAG_NEEDS_VALUE` "
            "in `src/click/_utils.py`), which breaks copying/pickling `Parameter`, `Option`, and `Command` objects.\n"
            "Fix `Sentinel` in `src/click/_utils.py` so `copy.copy(member) is member`, "
            "`copy.deepcopy(member) is member`, and `pickle.loads(pickle.dumps(member)) is member` "
            "all preserve the exact singleton `Sentinel` member across pickle protocols.\n"
            "Do NOT modify any files under `tests/`."
        ),
    },
    {
        "instance_id": "pallets__click-pr3578",
        "fix_commit": "762c97eef7c1b3779678992f26a553a2a8c80793",
        "test_file": "tests/test_basic.py",
        "problem_statement": (
            "In `pallets/click`, CLI usage synopsis for optional `Argument` parameters whose type already "
            "wraps its metavar in square brackets (such as `click.Choice(['a', 'b', 'c'])` -> `[a|b|c]`) "
            "produces ugly double square brackets like `[[a|b|c]]` or `[[a|b|c]]...` instead of `[a|b|c]` or `[a|b|c]...`.\n"
            "Fix `Argument.make_metavar` / `Argument.get_usage_pieces` in `src/click/core.py` so optional "
            "arguments whose metavar already starts with `[` and ends with `]` are NOT wrapped in an extra pair of brackets.\n"
            "Do NOT modify any files under `tests/`."
        ),
    },
    {
        "instance_id": "pallets__click-pr3884",
        "fix_commit": "c53d3732b98c764932e146c007146ad402acb229",
        "test_file": "tests/test_options.py",
        "problem_statement": (
            "In `pallets/click`, `Option` with `show_envvar=True` has two bugs in `src/click/core.py`:\n"
            "1. When `envvar` is a sequence (e.g. `['FOO', 'BAR']`), error messages print the raw Python `repr` of "
            "the sequence instead of formatting all environment variable names cleanly (comma-separated, matching help output).\n"
            "2. When `envvar` is empty (such as `[]` or `\"\"`), help and error messages still display a broken "
            "empty envvar hint (e.g. `[env var: ]`) instead of behaving identically to `envvar=None`.\n"
            "Fix both behaviors in `src/click/core.py` WITHOUT modifying any files under `tests/`."
        ),
    },
]


def ensure_click_repo() -> Path:
    cached = Path(tempfile.gettempdir()) / "pc_oss_probe_click"
    if (cached / ".git").exists():
        # Verify all 3 real commits are present
        ok = all(
            subprocess.run(
                ["git", "cat-file", "-e", f"{spec['fix_commit']}^{{commit}}"],
                cwd=str(cached),
                capture_output=True,
                check=False,
            ).returncode
            == 0
            for spec in REAL_CLICK_INSTANCES
        )
        if ok:
            return cached
    if cached.exists():
        import shutil

        shutil.rmtree(cached, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "220", "https://github.com/pallets/click.git", str(cached)],
        check=True,
    )
    return cached


def extract_real_instances(repo_dir: Path) -> list[SweBenchInstance]:
    instances: list[SweBenchInstance] = []
    for spec in REAL_CLICK_INSTANCES:
        fix_sha = spec["fix_commit"]
        base_sha = subprocess.run(
            ["git", "rev-parse", f"{fix_sha}~1"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        test_patch = subprocess.run(
            ["git", "diff", f"{fix_sha}~1", fix_sha, "--", spec["test_file"]],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        verify_cmd = (
            f'"{sys.executable}" -c '
            f'"import sys, pytest; sys.path.insert(0, \'src\'); '
            f'raise SystemExit(pytest.main([\'-q\', \'{spec["test_file"]}\']))"'
        )
        instances.append(
            SweBenchInstance(
                instance_id=spec["instance_id"],
                repo="pallets/click",
                base_commit=base_sha,
                problem_statement=spec["problem_statement"],
                test_patch=test_patch,
                verify_command=verify_cmd,
                local_repo_path=str(repo_dir),
            )
        )
    return instances


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[3]
    env_file = pkg_root / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY required in patchcraft/.env")

    litellm.suppress_debug_info = True
    repo_dir = ensure_click_repo()
    instances = extract_real_instances(repo_dir)

    out_dir = pkg_root / "docs" / "swebench_oss_runs" / "pallets_click"
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    runner = SweBenchLiteRunner(
        step_limit=22,
        cost_limit=0.45,
        command_timeout_sec=30,
        verify_timeout_sec=45,
        disallow_test_edits=True,
    )

    def _model_factory(_profile: str, _inst: SweBenchInstance) -> LitellmModel:
        return _FastFailLitellmModel(
            model_name="deepseek/deepseek-chat",
            context_window=64_000,
            cost_tracking="ignore_errors",
            model_kwargs={"api_key": api_key, "temperature": 0.0, "timeout": 45},
        )

    summary = runner.run_dataset(
        instances,
        profiles=["v0_baseline", "v3_full"],
        model_factory=_model_factory,
        model_name="deepseek/deepseek-chat",
        dataset_name="pallets/click-real-prs",
        output_dir=out_dir,
    )
    wall_total = round(time.perf_counter() - started, 2)

    # Also write EvalLeaderboardAggregator-compatible results.json (Shape 1: summaries + results)
    leaderboard_summaries: list[dict[str, Any]] = []
    for ps in summary.profile_summaries:
        leaderboard_summaries.append(
            {
                "profile_name": ps.profile,
                "total_tasks": ps.total_instances,
                "resolved_tasks": ps.resolved_count,
                "resolve_rate": round(ps.resolved_count / max(1, ps.total_instances), 4),
                "avg_steps": ps.avg_steps,
                "avg_cache_hit_rate": round(ps.avg_cache_hit_pct / 100.0, 4),
                "total_cost_usd": ps.total_cost_usd,
                "avg_duration_sec": ps.avg_wall_time_sec,
                "avg_diff_lines": ps.avg_diff_lines,
            }
        )

    results_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "dataset": "pallets/click (real upstream GitHub PRs: #3805, #3578, #3884)",
        "total_wall_time_sec": wall_total,
        "summaries": leaderboard_summaries,
        "results": [r.model_dump(mode="json") for r in summary.results],
    }
    (out_dir / "results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    md = summary.to_markdown()
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Total wall time: {wall_total}s | Artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
