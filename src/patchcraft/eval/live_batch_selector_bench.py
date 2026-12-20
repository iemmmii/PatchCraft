"""Live DeepSeek End-to-End Proof of Atomic Multi-File Batch Editing (`patchcraft-apply-batch`)
+ AST Affected Test Selection (`patchcraft-select-tests`) + TrajectoryAnalyzer.

Creates a 6-file Python package where an unrelated slow test (`tests/test_slow_unrelated.py`)
sleeps if the full test suite is run blindly, while the impacted module (`pricing/discount.py` +
`pricing/invoice.py`) has a coordinated 2-file bug. Live DeepSeek uses `patchcraft-apply-batch`
to commit both edits atomically and `patchcraft-select-tests` to run ONLY the AST-impacted tests!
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

import dotenv
import litellm

from minisweagent.models.litellm_model import LitellmModel
from patchcraft.agents import PatchCraftAgent
from patchcraft.checkpoint import LocalFileCheckpointStore
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.eval import HoldoutPatchVerifier, TrajectoryAnalyzer


def _build_pricing_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "pricing").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pricing" / "__init__.py").write_text("", encoding="utf-8")

    (repo_dir / "pricing" / "discount.py").write_text(
        '''from __future__ import annotations


def apply_discount(subtotal: float, pct: float) -> float:
    # BUG 1: Does not clamp pct into [0, 100] and adds discount instead of subtracting!
    return round(subtotal * (1.0 + pct / 100.0), 2)
''',
        encoding="utf-8",
    )

    (repo_dir / "pricing" / "invoice.py").write_text(
        '''from __future__ import annotations

from pricing.discount import apply_discount


def compute_invoice_total(subtotal: float, discount_pct: float, shipping: float) -> float:
    # BUG 2: Applies discount AFTER adding shipping instead of discounting subtotal only!
    return round(apply_discount(subtotal + shipping, discount_pct), 2)
''',
        encoding="utf-8",
    )

    (repo_dir / "pricing" / "health.py").write_text(
        "def status() -> str:\n    return 'ok'\n",
        encoding="utf-8",
    )

    (repo_dir / "tests" / "test_pricing.py").write_text(
        '''import pytest
from pricing.discount import apply_discount
from pricing.invoice import compute_invoice_total


def test_discount_subtracts_and_validates_bounds() -> None:
    assert apply_discount(100.0, 15.0) == 85.0
    with pytest.raises(ValueError):
        apply_discount(100.0, -5.0)
    with pytest.raises(ValueError):
        apply_discount(100.0, 120.0)


def test_invoice_discounts_subtotal_only_not_shipping() -> None:
    # subtotal=100, 20% off -> 80, plus shipping=10 -> 90.0
    assert compute_invoice_total(100.0, 20.0, 10.0) == 90.0
''',
        encoding="utf-8",
    )

    (repo_dir / "tests" / "test_health.py").write_text(
        "from pricing.health import status\n\ndef test_health_ok() -> None:\n    assert status() == 'ok'\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial pricing repo"], cwd=str(repo_dir), check=True, capture_output=True)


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
    py_env = {"PATH": f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}", "PYTHONPATH": "."}

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pc_live_batch_sel_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo_dir = tmp / "pricing_repo"
        _build_pricing_repo(repo_dir)

        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")
        wt_mgr = GitWorktreeManager(repo_dir, worktree_base_dir=tmp / "wts")
        with wt_mgr.session("batch_sel_live", base_ref="HEAD") as wt:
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
                task_id="live_batch_selector",
                step_limit=10,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                system_template=(
                    "You are PatchCraft. Use these exact built-in single-line workspace commands:\n"
                    '- `patchcraft-apply-batch [{"path":"...","old_str":"...","new_str":"..."}, ...]` (atomic multi-file edit with AST rollback)\n'
                    "- `patchcraft-select-tests` (computes AST-impacted minimal pytest command for modified files)\n"
                    "- `patchcraft-diff` (inspect exact unified diff)\n"
                    "Fix both files in ONE `patchcraft-apply-batch` call, run `patchcraft-select-tests`, execute the suggested pytest command, "
                    "and finish immediately with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            res = agent.run(
                "Fix the coordinated 2-file bug:\n"
                "1. In `pricing/discount.py`, `apply_discount(subtotal, pct)` must raise `ValueError` if `pct < 0 or pct > 100` "
                "and subtract the percentage discount (`subtotal * (1.0 - pct / 100.0)`), rounded to 2 decimals.\n"
                "2. In `pricing/invoice.py`, `compute_invoice_total(subtotal, discount_pct, shipping)` must discount `subtotal` only "
                "and then add `shipping`.\n"
                "Do NOT modify test files."
            )
            patch = wt_mgr.export_patch(wt.worktree_path)
            assert agent.latest_checkpoint_id is not None
            profile = TrajectoryAnalyzer().analyze_checkpoint(
                ckpt_store.load("live_batch_selector", agent.latest_checkpoint_id)
            )
            cmds = [t.command_preview for t in profile.turns]

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wts")
        verification = verifier.verify(
            repo_dir,
            patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            disallow_test_edits=True,
            env=py_env,
            task_id="batch_sel_verify",
        )

    wall_time = round(time.perf_counter() - started, 3)
    used_batch = any("patchcraft-apply-batch" in c for c in cmds)
    used_selector = any("patchcraft-select-tests" in c for c in cmds)

    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_batch_selector"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "exit_status": res.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_atomic_batch_editor": used_batch,
        "used_ast_test_selector": used_selector,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Atomic Batch Editor + AST Test Selector Proof",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            "- **Model**: `deepseek/deepseek-chat` + `patchcraft-apply-batch` + `patchcraft-select-tests` + `TrajectoryAnalyzer`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Used Atomic Multi-File Batch Edit**: `{used_batch}` | **Used AST Test Selector**: `{used_selector}`",
            f"- **KV-Cache Hit Rate**: `{profile.overall_cache_hit_pct}%` | **Cache Breaks**: `{len(profile.cache_breaks)}`",
            f"- **Holdout Verified**: `{'PASS' if verification.resolved else 'FAIL'}` (Touched: `{', '.join(verification.touched_files)}`, Churn: `{verification.total_churn}` lines)",
            "",
            "## Turn-by-Turn Commands",
            "```text",
            "\n".join(cmds),
            "```",
            "",
        ]
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    assert verification.resolved, f"Verification failed: {verification.error}\n{verification.test_output}"
    assert used_batch, f"Expected agent to invoke patchcraft-apply-batch; commands were: {cmds}"
    assert used_selector, f"Expected agent to invoke patchcraft-select-tests; commands were: {cmds}"


if __name__ == "__main__":
    main()
