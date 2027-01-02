"""Live DeepSeek End-to-End Proof: Backwards-Compatible API Evolution Guard + Git Churn Risk + Bottleneck Profiler.

Constructs a Python pricing repo with commit history where `pricing/quote.py` is a high-churn bugspot.
New requirements demand supporting a coupon discount on `build_quote(subtotal, tax_rate)` WITHOUT breaking
existing callers that invoke `build_quote(100.0, 0.10)` with 2 arguments (`ApiBreakingChangeDetector`
verifies zero public signature breakage via `patchcraft-check-breaking`), plus `$0` deterministic replay
and `TrajectoryBottleneckAnalyzer` grading!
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
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.eval import (
    HoldoutPatchVerifier,
    TrajectoryAnalyzer,
    TrajectoryBottleneckAnalyzer,
    TrajectoryReplayVerifier,
)
from patchcraft.guards import ApiBreakingChangeDetector, PatchSecurityScanner, SubmissionGuardConfig


def build_quote_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "pricing").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "pricing" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pricing" / "constants.py").write_text("DEFAULT_CURRENCY = 'USD'\n", encoding="utf-8")
    (repo_dir / "pricing" / "quote.py").write_text(
        "from __future__ import annotations\n\n"
        "def build_quote(subtotal: float, tax_rate: float) -> float:\n"
        "    return round(subtotal * (1.0 + tax_rate), 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_quote.py").write_text(
        "from pricing.quote import build_quote\n\n"
        "def test_legacy_two_arg_call_preserved():\n"
        "    assert build_quote(100.0, 0.10) == 110.0\n\n"
        "def test_optional_discount_pct_applied_before_tax():\n"
        "    assert build_quote(100.0, 0.10, discount_pct=20.0) == 88.0\n"
        "    assert build_quote(100.0, 0.10, discount_pct=0.0) == 110.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "chore: initial quote engine"], cwd=str(repo_dir), check=True, capture_output=True)

    # Seed realistic bug-fix history on pricing/quote.py so patchcraft-churn-risk highlights it
    (repo_dir / "pricing" / "quote.py").write_text(
        "from __future__ import annotations\n\n"
        "def build_quote(subtotal: float, tax_rate: float) -> float:\n"
        "    if subtotal < 0:\n"
        "        raise ValueError('subtotal must be non-negative')\n"
        "    return round(subtotal * (1.0 + tax_rate), 2)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "pricing/quote.py"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "fix: reject negative subtotal in quote"], cwd=str(repo_dir), check=True, capture_output=True)

    holdout_file = repo_dir / "tests" / "test_quote_holdout.py"
    holdout_file.write_text(
        "import pytest\n"
        "from pricing.quote import build_quote\n\n"
        "def test_holdout_discount_bounds_and_compat():\n"
        "    assert build_quote(200.0, 0.05) == 210.0\n"
        "    assert build_quote(200.0, 0.05, discount_pct=10.0) == 189.0\n"
        "    assert build_quote(50.0, 0.0, discount_pct=100.0) == 0.0\n"
        "    with pytest.raises(ValueError):\n"
        "        build_quote(-1.0, 0.1)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_quote_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_quote_holdout.py"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True)
    if holdout_file.exists():
        holdout_file.unlink()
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
    with tempfile.TemporaryDirectory(prefix="pc_live_breaking_guard_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "quote_repo"
        holdout_patch = build_quote_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("breaking_guard_live", base_ref="HEAD") as wt:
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
                task_id="live_breaking_guard",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    "- `patchcraft-churn-risk`\n"
                    "- `patchcraft-read-symbol <symbol>`\n"
                    '- `patchcraft-edit {"path": "...", "old_str": "...", "new_str": "..."}`\n'
                    "- `patchcraft-check-breaking HEAD`\n"
                    "- `patchcraft-review`\n"
                    "- `pytest -q`\n"
                    "Finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` once all checks pass."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Add optional `discount_pct: float = 0.0` support (applied before tax: `discounted = subtotal * (1.0 - discount_pct / 100.0)`) "
                "to `build_quote` in `pricing/quote.py` WITHOUT breaking legacy 2-arg callers (do NOT edit test files):\n"
                "1. Inspect repo churn risk via `patchcraft-churn-risk`.\n"
                "2. Read and update `pricing/quote.py` with `patchcraft-edit`.\n"
                "3. Verify zero breaking API changes via `patchcraft-check-breaking HEAD`, run `pytest -q` and `patchcraft-review`, then submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            breaking_check = ApiBreakingChangeDetector().check_working_tree(wt.worktree_path, base_ref="HEAD")
            latest_ckpt = ckpt_store.load_latest("live_breaking_guard")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)
            bottleneck = TrajectoryBottleneckAnalyzer().analyze_file(ckpt_file)

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_churn_risk = "[GIT CHURN RISK PROFILE]" in all_obs
            used_breaking_guard = "[API BREAKING-CHANGE CHECK: CLEAN]" in all_obs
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
            task_id="breaking_guard_holdout",
        )
        replay_report = TrajectoryReplayVerifier().replay_checkpoint(
            ckpt_file,
            repo,
            expected_patch=model_patch,
            env=py_env,
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_breaking_guard"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "churn_risk_api_breaking_guard_replay",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_churn_risk": used_churn_risk,
        "used_breaking_guard_clean": used_breaking_guard,
        "used_review_approve": used_review,
        "breaking_check_clean": breaking_check.clean,
        "compatible_api_evolutions": breaking_check.compatible_changes,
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
            "# PatchCraft Live DeepSeek Benchmark: Git Churn Risk + AST API Breaking-Change Guard + `$0` Replay",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s` | **Cache Grade**: `{bottleneck.cache_efficiency_grade}`",
            f"- **Capabilities Verified**: `churn_risk_used={used_churn_risk}`, `breaking_guard_clean={used_breaking_guard}` (`compatible_evolutions={breaking_check.compatible_changes}`), `review_approve={used_review}`, `offline_replay_pass={replay_report.passed}` (`{replay_report.wall_time_sec}s`, `$0.00`, SHA-256 matched=`{replay_report.patch_matched}`)",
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
    assert used_churn_risk and used_breaking_guard and breaking_check.clean
    assert replay_report.passed, f"Offline replay failed: {replay_report.format_text()}"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
