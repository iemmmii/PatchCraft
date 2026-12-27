"""Live DeepSeek End-to-End Proof: Tree-sitter `rename_symbol` Multi-File Refactor + `$0` Replay.

Constructs a realistic 3-file Python order-processing repo (`orders/fees.py`, `orders/checkout.py`,
`orders/audit.py`) where the public function `compute_fee` must be refactored to `calculate_service_fee`
across all production files WITHOUT corrupting:
  - sibling identifier `compute_fee_legacy`
  - log/audit string literals containing `"compute_fee"`
  - comments referencing `# compute_fee`
Verified offline by `HoldoutPatchVerifier` (disallowing test edits), `PatchSecurityScanner` (`CLEAN`),
and `$0` deterministic `TrajectoryReplayVerifier` (100% SHA-256 parity).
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
from patchcraft.eval import HoldoutPatchVerifier, TrajectoryAnalyzer, TrajectoryReplayVerifier
from patchcraft.guards import PatchSecurityScanner, SubmissionGuardConfig


def build_orders_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "orders").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "orders" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "orders" / "fees.py").write_text(
        "from __future__ import annotations\n\n"
        "# compute_fee historical note: keep compute_fee_legacy for v1 clients\n"
        "def compute_fee(amount: float) -> float:\n"
        "    return round(amount * 0.03, 2)\n\n"
        "def compute_fee_legacy(amount: float) -> float:\n"
        "    return round(amount * 0.05, 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "orders" / "checkout.py").write_text(
        "from __future__ import annotations\n\n"
        "from orders.fees import compute_fee, compute_fee_legacy\n\n"
        "def checkout_total(subtotal: float, *, legacy: bool = False) -> float:\n"
        "    fee = compute_fee_legacy(subtotal) if legacy else compute_fee(subtotal)\n"
        "    return round(subtotal + fee, 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "orders" / "audit.py").write_text(
        "from __future__ import annotations\n\n"
        "from orders.fees import compute_fee\n\n"
        "AUDIT_TAG = 'compute_fee'\n\n"
        "def build_fee_record(amount: float) -> dict[str, object]:\n"
        "    return {'tag': AUDIT_TAG, 'fee': compute_fee(amount)}\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_orders.py").write_text(
        "from orders.audit import AUDIT_TAG, build_fee_record\n"
        "from orders.checkout import checkout_total\n"
        "from orders.fees import calculate_service_fee, compute_fee_legacy\n\n"
        "def test_renamed_symbol_and_preserved_legacy_and_audit_tag():\n"
        "    assert calculate_service_fee(100.0) == 3.0\n"
        "    assert compute_fee_legacy(100.0) == 5.0\n"
        "    assert checkout_total(100.0) == 103.0\n"
        "    assert checkout_total(100.0, legacy=True) == 105.0\n"
        "    assert AUDIT_TAG == 'compute_fee'\n"
        "    assert build_fee_record(200.0) == {'tag': 'compute_fee', 'fee': 6.0}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init orders repo"], cwd=str(repo_dir), check=True, capture_output=True)

    holdout_file = repo_dir / "tests" / "test_orders_holdout.py"
    holdout_file.write_text(
        "import orders.fees as fees_mod\n"
        "from orders.audit import build_fee_record\n"
        "from orders.checkout import checkout_total\n\n"
        "def test_holdout_old_name_removed_and_legacy_intact():\n"
        "    assert not hasattr(fees_mod, 'compute_fee')\n"
        "    assert hasattr(fees_mod, 'calculate_service_fee')\n"
        "    assert hasattr(fees_mod, 'compute_fee_legacy')\n"
        "    assert checkout_total(50.0) == 51.5\n"
        "    assert build_fee_record(50.0) == {'tag': 'compute_fee', 'fee': 1.5}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_orders_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_orders_holdout.py"],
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
    with tempfile.TemporaryDirectory(prefix="pc_live_ast_rename_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "orders_repo"
        holdout_patch = build_orders_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("ast_rename_live", base_ref="HEAD") as wt:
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
                task_id="live_ast_rename",
                step_limit=10,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    '- `patchcraft-rename-symbol {"old_name": "...", "new_name": "...", "scope_glob": "orders/*.py", "dry_run": true|false}`\n'
                    "- `patchcraft-review` (AST-aware semantic & security self-review)\n"
                    "- `pytest -q` (verify tests)\n"
                    "Finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` once tests pass."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Tests fail because `compute_fee` must be renamed to `calculate_service_fee` across `orders/*.py` "
                "(do NOT edit test files, do NOT alter `compute_fee_legacy` or the `AUDIT_TAG = 'compute_fee'` string literal):\n"
                "1. Preview the refactor with `patchcraft-rename-symbol` (`dry_run: true`, `scope_glob: \"orders/*.py\"`).\n"
                "2. Apply it with `dry_run: false`, run `pytest -q` and `patchcraft-review`, then submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            latest_ckpt = ckpt_store.load_latest("live_ast_rename")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_dry_run = "[AST RENAME SYMBOL: DRY-RUN PREVIEW]" in all_obs
            used_applied = "[AST RENAME SYMBOL: APPLIED]" in all_obs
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
            task_id="ast_rename_holdout",
        )
        replay_report = TrajectoryReplayVerifier().replay_checkpoint(
            ckpt_file,
            repo,
            expected_patch=model_patch,
            env=py_env,
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_ast_rename"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "treesitter_ast_rename_refactor",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_dry_run_preview": used_dry_run,
        "used_ast_rename_apply": used_applied,
        "used_review_approve": used_review,
        "deterministic_replay": replay_report.model_dump(mode="json", exclude={"replayed_diff"}),
        "security_scan_clean": sec_report.clean,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: Tree-sitter AST `rename_symbol` Refactoring + `$0` Replay",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Capabilities Verified**: `dry_run_preview={used_dry_run}`, `ast_rename_applied={used_applied}`, `review_approve={used_review}`, `offline_replay_pass={replay_report.passed}` (`{replay_report.wall_time_sec}s`, `$0.00`, SHA-256 matched=`{replay_report.patch_matched}`)",
            f"- **KV-Cache Hit**: `{profile.overall_cache_hit_pct}%` (`{profile.cached_tokens:,}` / `{profile.prompt_tokens:,}` prompt tokens) | **Cache Breaks**: `{len(profile.cache_breaks)}`",
            f"- **Holdout Verification**: `{'PASS' if verification.resolved else 'FAIL'}` (churn=`{verification.total_churn}` lines across 3 files, disallowed_test_edits=`{len(verification.disallowed_test_edits)}`, security=`{'CLEAN' if sec_report.clean else 'ALERT'}`)",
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
    assert used_applied, "Expected agent to apply patchcraft-rename-symbol!"
    assert replay_report.passed, f"Offline replay failed: {replay_report.format_text()}"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
