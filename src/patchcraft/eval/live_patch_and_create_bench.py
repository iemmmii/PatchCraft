"""Live DeepSeek End-to-End Proof: `create_file` + Atomic `apply_patch` + `ContextBudgetMonitor`.

Constructs a realistic Python billing service repository requiring:
  1. Creating a brand-new `billing/rounding.py` helper module via `patchcraft-create-file`
     (half-up cent rounding using `Decimal` to avoid binary float drift)
  2. Patching `billing/invoice.py` via atomic unified diff `patchcraft-apply-patch` (with auto Git snapshot
     + AST syntax verification) to compute subtotal, discount, tax, and rounded total cleanly
  3. Inspecting live step/cost/KV-Cache telemetry via `patchcraft-status` (`ContextBudgetMonitor`)
  4. Passing hidden holdout edge-case tests (`HoldoutPatchVerifier`) with 0 disallowed test edits &
     clean `PatchSecurityScanner` audit.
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
from patchcraft.eval import HoldoutPatchVerifier, TrajectoryAnalyzer
from patchcraft.guards import PatchSecurityScanner, SubmissionGuardConfig


def build_billing_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "billing").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "billing" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "billing" / "invoice.py").write_text(
        "from __future__ import annotations\n\n"
        "def compute_invoice_total(unit_price: float, quantity: int, tax_rate: float = 0.0) -> float:\n"
        "    \"\"\"Compute invoice total rounded to 2 decimal places using half-up cent rounding.\"\"\"\n"
        "    if quantity < 0 or unit_price < 0 or tax_rate < 0:\n"
        "        raise ValueError('Negative values are not allowed')\n"
        "    # BUG: binary float arithmetic + Python banker's round() causes 0.005 drift!\n"
        "    gross = unit_price * quantity * (1.0 + tax_rate)\n"
        "    return round(gross, 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_invoice.py").write_text(
        "from billing.invoice import compute_invoice_total\n"
        "from billing.rounding import round_cents_half_up\n\n"
        "def test_round_cents_half_up_helper_exists_and_handles_midpoint():\n"
        "    assert round_cents_half_up('2.675') == 2.68\n"
        "    assert round_cents_half_up('1.005') == 1.01\n\n"
        "def test_invoice_total_uses_exact_decimal_half_up():\n"
        "    assert compute_invoice_total(1.005, 1, 0.0) == 1.01\n"
        "    assert compute_invoice_total(0.1, 3, 0.0) == 0.3\n"
        "    assert compute_invoice_total(19.99, 2, 0.075) == 42.98\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init billing service"], cwd=str(repo_dir), check=True, capture_output=True)

    # Hidden holdout test: zero quantity, negative guard, exact Decimal midpoints
    holdout_file = repo_dir / "tests" / "test_invoice_holdout.py"
    holdout_file.write_text(
        "import pytest\n"
        "from billing.invoice import compute_invoice_total\n"
        "from billing.rounding import round_cents_half_up\n\n"
        "def test_holdout_decimal_precision_and_negative_validation():\n"
        "    assert round_cents_half_up(2.345) == 2.35\n"
        "    assert round_cents_half_up(0) == 0.0\n"
        "    assert compute_invoice_total(2.675, 1, 0.0) == 2.68\n"
        "    assert compute_invoice_total(10.0, 0, 0.2) == 0.0\n"
        "    with pytest.raises(ValueError):\n"
        "        compute_invoice_total(-1.0, 1, 0.0)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_invoice_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_invoice_holdout.py"],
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
    with tempfile.TemporaryDirectory(prefix="pc_live_patch_create_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "billing_repo"
        holdout_patch = build_billing_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("patch_create_live", base_ref="HEAD") as wt:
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
                task_id="live_patch_and_create",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                enable_budget_advisory=True,
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    '- `patchcraft-create-file {"path": "...", "content": "..."}` (create new file with AST syntax verification)\n'
                    '- `patchcraft-apply-patch {"diff": "--- a/...\\n+++ b/...\\n@@ ... @@\\n..."}` (atomic unified diff with snapshot & rollback)\n'
                    "- `patchcraft-status` (inspect step/cost/KV-Cache budget telemetry)\n"
                    "- `pytest -q` (verify tests)\n"
                    "Finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` once tests pass."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Fix the failing billing invoice tests (`pytest -q`):\n"
                "1. Create `billing/rounding.py` using `patchcraft-create-file` exporting `round_cents_half_up(value) -> float` "
                "using `Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)`.\n"
                "2. Update `billing/invoice.py` using `patchcraft-apply-patch` (unified diff) to compute `gross` with exact `Decimal(str(...))` "
                "and return `round_cents_half_up(gross)` (do NOT edit any test files).\n"
                "3. Run `pytest -q` and `patchcraft-status`, then submit."
            )
            result = agent.run(task_prompt)
            # Track untracked new files before exporting unified patch so billing/rounding.py is included!
            subprocess.run(["git", "add", "-N", "billing/rounding.py"], cwd=str(wt.worktree_path), check=False)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            latest_ckpt = ckpt_store.load_latest("live_patch_and_create")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)
            budget_snap = agent.get_budget_snapshot().model_dump(mode="json")

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_create_file = "Created billing/rounding.py" in all_obs
            used_apply_patch = "Applied unified diff atomically" in all_obs
            used_budget_status = "[PATCHCRAFT BUDGET STATUS:" in all_obs

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt")
        verification = verifier.verify(
            repo,
            model_patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            holdout_test_patch=holdout_patch,
            disallow_test_edits=True,
            timeout_sec=30,
            env=py_env,
            task_id="patch_and_create_holdout",
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_patch_and_create"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "create_file_apply_patch_budget_monitor",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_create_file": used_create_file,
        "used_apply_patch": used_apply_patch,
        "used_budget_status": used_budget_status,
        "budget_snapshot": budget_snap,
        "security_scan_clean": sec_report.clean,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: `create_file` + Atomic `apply_patch` + `ContextBudgetMonitor`",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Tools Verified**: `create_file={used_create_file}`, `apply_patch={used_apply_patch}`, `budget_status={used_budget_status}`",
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
    assert used_create_file, "Expected agent to invoke patchcraft-create-file!"
    assert used_apply_patch, "Expected agent to invoke patchcraft-apply-patch!"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
