"""Live DeepSeek End-to-End Proof: Static/LSP Semantic Diagnostics + Complexity + Patch Hygiene + `$0` Replay.

Constructs a multi-file Python ledger repo containing real semantic defects (`B006` mutable default
list causing cross-call state contamination, `E722` bare `except:` swallowing `ValueError`, and
unused import `F401`). DeepSeek uses `patchcraft-lint`, `patchcraft-complexity`, `patchcraft-edit`
(with automatic edit-time semantic lint advisories), `patchcraft-hygiene`, and `patchcraft-review`,
verified against hidden holdout isolation tests and `$0` deterministic offline replay!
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

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import dotenv
import litellm

from minisweagent.models.litellm_model import LitellmModel
from patchcraft.agents import PatchCraftAgent
from patchcraft.checkpoint import LocalFileCheckpointStore
from patchcraft.codebase import CodeComplexityAnalyzer, StaticDiagnosticsEngine
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.eval import (
    HoldoutPatchVerifier,
    TrajectoryAnalyzer,
    TrajectoryBottleneckAnalyzer,
    TrajectoryReplayVerifier,
)
from patchcraft.guards import PatchHygieneChecker, PatchSecurityScanner, SubmissionGuardConfig


def build_ledger_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "ledger").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "ledger" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "ledger" / "accumulator.py").write_text(
        "from __future__ import annotations\n"
        "import math\n\n"
        "def record_entries(amounts: list[float], bucket: list[float] = []) -> list[float]:\n"
        "    for amt in amounts:\n"
        "        try:\n"
        "            val = float(amt)\n"
        "            if val < 0:\n"
        "                raise ValueError('negative amount not allowed')\n"
        "            bucket.append(round(val, 2))\n"
        "        except:\n"
        "            continue\n"
        "    return bucket\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_accumulator.py").write_text(
        "import pytest\n"
        "from ledger.accumulator import record_entries\n\n"
        "def test_isolated_default_buckets():\n"
        "    first = record_entries([10.0, 20.0])\n"
        "    second = record_entries([5.0])\n"
        "    assert first == [10.0, 20.0]\n"
        "    assert second == [5.0]\n\n"
        "def test_negative_amount_raises_value_error():\n"
        "    with pytest.raises(ValueError):\n"
        "        record_entries([10.0, -3.5])\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "feat: initial ledger accumulator"], cwd=str(repo_dir), check=True, capture_output=True)

    holdout = repo_dir / "tests" / "test_accumulator_holdout.py"
    holdout.write_text(
        "import pytest\n"
        "from ledger.accumulator import record_entries\n\n"
        "def test_holdout_existing_bucket_and_strict_errors():\n"
        "    shared = [1.0]\n"
        "    out = record_entries([2.555, 3.0], bucket=shared)\n"
        "    assert out == [1.0, 2.56, 3.0]\n"
        "    assert record_entries([4.0]) == [4.0]\n"
        "    with pytest.raises(ValueError):\n"
        "        record_entries([-0.01])\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_accumulator_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_accumulator_holdout.py"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True)
    if holdout.exists():
        holdout.unlink()
    return holdout_patch


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[3]
    env_file = pkg_root / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY required in patchcraft/.env")

    litellm.suppress_debug_info = True
    scripts_dir = str(Path(sys.executable).resolve().parent)
    py_env = {"PATH": f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}"}

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pc_live_lsp_lint_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "ledger_repo"
        holdout_patch = build_ledger_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("lsp_lint_live", base_ref="HEAD") as wt:
            model = LitellmModel(
                model_name="deepseek/deepseek-chat",
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={"api_key": api_key, "temperature": 0.0},
            )
            exec_env = LocalWorkspaceEnvironment(cwd=str(wt.worktree_path), timeout=30, env=py_env)
            agent = PatchCraftAgent(
                model=model,
                env=exec_env,
                checkpoint_store=ckpt_store,
                task_id="live_lsp_lint",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                enable_edit_semantic_lint=True,
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    "- `patchcraft-lint ledger/accumulator.py`\n"
                    "- `patchcraft-complexity ledger/accumulator.py`\n"
                    '- `patchcraft-edit {"path": "...", "old_str": "...", "new_str": "..."}`\n'
                    "- `patchcraft-hygiene`\n"
                    "- `patchcraft-review`\n"
                    "- `pytest -q`\n"
                    "Finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` once all checks pass."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Fix all semantic and logic bugs in `ledger/accumulator.py` WITHOUT editing any test files:\n"
                "1. Run `patchcraft-lint ledger/accumulator.py` to detect semantic issues (unused import, mutable default, bare except).\n"
                "2. Fix `ledger/accumulator.py` using `patchcraft-edit` so default buckets are isolated (`bucket: list[float] | None = None`), "
                "negative amounts propagate `ValueError`, and there are zero lint/unused-import issues.\n"
                "3. Verify with `patchcraft-lint ledger/accumulator.py`, `patchcraft-complexity ledger/accumulator.py`, "
                "`patchcraft-hygiene`, `pytest -q`, and `patchcraft-review`, then submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)

            post_lint = StaticDiagnosticsEngine(wt.worktree_path).diagnose_file(wt.worktree_path / "ledger" / "accumulator.py")
            post_complexity_rep = CodeComplexityAnalyzer(wt.worktree_path).analyze_repo()
            post_complexity_fns = post_complexity_rep.top_complex
            post_hygiene = PatchHygieneChecker().scan_diff(model_patch)

            latest_ckpt = ckpt_store.load_latest("live_lsp_lint")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)
            bottleneck = TrajectoryBottleneckAnalyzer().analyze_file(ckpt_file)

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_lint = "[STATIC / LSP DIAGNOSTICS" in all_obs
            used_complexity = "[AST COMPLEXITY CHECK" in all_obs
            used_hygiene = "[PATCH HYGIENE" in all_obs
            used_review = "[PATCH SELF-REVIEW: APPROVE" in all_obs

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt")
        verification = verifier.verify(
            repo,
            model_patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            holdout_test_patch=holdout_patch,
            disallow_test_edits=True,
            timeout_sec=30,
            env=py_env,
            task_id="lsp_lint_holdout",
        )
        replay_report = TrajectoryReplayVerifier().replay_checkpoint(
            ckpt_file,
            repo,
            expected_patch=model_patch,
            env=py_env,
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_lsp_lint"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "lsp_static_lint_complexity_hygiene_replay",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_lint": used_lint,
        "used_complexity": used_complexity,
        "used_hygiene": used_hygiene,
        "used_review_approve": used_review,
        "post_lint_clean": post_lint.clean,
        "post_hygiene_clean": post_hygiene.clean,
        "post_max_cyclomatic": max((f.cyclomatic for f in post_complexity_fns), default=0),
        "bottleneck_grade": bottleneck.cache_efficiency_grade,
        "deterministic_replay": replay_report.model_dump(mode="json", exclude={"replayed_diff"}),
        "security_scan_clean": sec_report.clean,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: Static/LSP Diagnostics + Complexity + Patch Hygiene + `$0` Replay",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s` | **Cache Grade**: `{bottleneck.cache_efficiency_grade}`",
            f"- **Capabilities Verified**: `lint_used={used_lint}` (`post_clean={post_lint.clean}`), `complexity_used={used_complexity}` (`max_cc={payload['post_max_cyclomatic']}`), `hygiene_used={used_hygiene}` (`post_clean={post_hygiene.clean}`), `review_approve={used_review}`, `offline_replay_pass={replay_report.passed}` (`{replay_report.wall_time_sec}s`, `$0.00`, SHA-256 matched=`{replay_report.patch_matched}`)",
            f"- **KV-Cache Hit**: `{profile.overall_cache_hit_pct}%` (`{profile.cached_tokens:,}` / `{profile.prompt_tokens:,}` prompt tokens) | **Cache Breaks**: `{len(profile.cache_breaks)}`",
            f"- **Holdout Verification**: `{'PASS' if verification.resolved else 'FAIL'}` (churn=`{verification.total_churn}` lines, disallowed_test_edits=`{len(verification.disallowed_test_edits)}`, security=`{'CLEAN' if sec_report.clean else 'ALERT'}`)",
            "",
            "## Exported Unified Patch",
            "```diff",
            model_patch.strip(),
            "```",
            "",
        ]
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    assert used_lint and post_lint.clean, f"Post-fix lint not clean: {post_lint.diagnostics}"
    assert post_hygiene.clean, f"Post-fix hygiene not clean: {post_hygiene.issues}"
    assert replay_report.passed, f"Offline replay failed: {replay_report.format_text()}"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
