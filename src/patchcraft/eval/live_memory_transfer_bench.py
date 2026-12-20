"""Live DeepSeek Cross-Task Episodic Memory Transfer Benchmark + TrajectoryAnalyzer Profile.

Evaluates a 2-task sequence on the same multi-file repository with an obscure domain-specific
build/test convention (`scripts/run_checks.py --strict-env` + required `APP_MODE=strict` env flag)
to empirically demonstrate cross-task episodic memory recall (`<episodic_memory>`):
  - Task 1 (Cold Start, empty EpisodicMemoryStore): Discovers the repository convention & fixes
    a currency-rounding bug, automatically distilling a `RepairLesson` into JSONL memory.
  - Task 2 (Warm Recall, populated EpisodicMemoryStore): Receives the BM25-recalled `<episodic_memory>`
    in its static KV-Cache-friendly prefix and fixes a related tax-calculation bug in the same repo.

Both runs are profiled offline via `TrajectoryAnalyzer` (step counts, KV-Cache hit %, cache breaks,
and token cost) and archived under `docs/eval_runs/deepseek_memory_transfer/`.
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
from patchcraft.memory import EpisodicMemoryStore


def _build_billing_repo(repo_dir: Path) -> None:
    """Create a multi-file Python billing service with a custom verification runner script."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "billing").mkdir()
    (repo_dir / "scripts").mkdir()
    (repo_dir / "tests").mkdir()

    (repo_dir / "billing" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "billing" / "money.py").write_text(
        '''from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP


def round_cents(amount: Decimal) -> Decimal:
    # BUG A: Uses float truncation instead of Decimal ROUND_HALF_UP to 0.01!
    return Decimal(str(int(float(amount) * 100) / 100))


def compute_tax(subtotal: Decimal, rate: Decimal) -> Decimal:
    # BUG B: Does not reject negative subtotal/rate and forgets to round result to 0.01!
    return subtotal * rate
''',
        encoding="utf-8",
    )

    (repo_dir / "tests" / "test_billing.py").write_text(
        '''import os
from decimal import Decimal
import pytest
from billing.money import compute_tax, round_cents


def test_round_cents_half_up() -> None:
    assert os.environ.get("BILLING_STRICT_CHECK") == "1", "Must run via scripts/verify_billing.py!"
    assert round_cents(Decimal("1.005")) == Decimal("1.01")
    assert round_cents(Decimal("2.345")) == Decimal("2.35")


def test_compute_tax_rounding_and_validation() -> None:
    assert os.environ.get("BILLING_STRICT_CHECK") == "1", "Must run via scripts/verify_billing.py!"
    assert compute_tax(Decimal("19.99"), Decimal("0.0825")) == Decimal("1.65")
    with pytest.raises(ValueError):
        compute_tax(Decimal("-1.00"), Decimal("0.08"))
''',
        encoding="utf-8",
    )

    (repo_dir / "scripts" / "verify_billing.py").write_text(
        '''import os
import subprocess
import sys

env = dict(os.environ)
env["BILLING_STRICT_CHECK"] = "1"
env["PYTHONPATH"] = "."
target = sys.argv[1] if len(sys.argv) > 1 else "tests/test_billing.py"
raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", target], env=env))
''',
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial billing repo"], cwd=str(repo_dir), check=True, capture_output=True)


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

    with tempfile.TemporaryDirectory(prefix="pc_live_mem_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo_dir = tmp / "billing_repo"
        _build_billing_repo(repo_dir)

        memory_store = EpisodicMemoryStore(tmp / "episodic_memory.jsonl")
        ckpt_store = LocalFileCheckpointStore(tmp / "checkpoints")
        wt_mgr = GitWorktreeManager(repo_dir, worktree_base_dir=tmp / "wts")
        analyzer = TrajectoryAnalyzer()
        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wts")

        def run_episode(task_id: str, prompt: str, test_filter: str) -> dict:
            t0 = time.perf_counter()
            with wt_mgr.session(task_id, base_ref="HEAD") as wt:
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
                    memory_store=memory_store,
                    task_id=task_id,
                    step_limit=10,
                    cost_limit=0.25,
                    enable_repo_map=True,
                    repo_root_for_map=str(wt.worktree_path),
                    workspace_root_for_editor=str(wt.worktree_path),
                    enable_episodic_memory=True,
                    memory_repo_name="billing-service",
                    system_template=(
                        "You are PatchCraft. Fix the requested bug cleanly in `billing/money.py` without editing test files, "
                        "run the repo's verification script, and immediately finish with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
                    ),
                    instance_template="{{ task }}",
                    context={"context_class": "full"},
                )
                res = agent.run(prompt)
                patch = wt_mgr.export_patch(wt.worktree_path)
                recalled_text = str(agent.extra_template_vars.get("episodic_memory", ""))
                assert agent.latest_checkpoint_id is not None
                state = ckpt_store.load(task_id, agent.latest_checkpoint_id)
                profile = analyzer.analyze_checkpoint(state)

            verify_res = verifier.verify(
                repo_dir,
                patch,
                verify_command=f'"{sys.executable}" scripts/verify_billing.py "{test_filter}"',
                disallow_test_edits=True,
                env=py_env,
                task_id=f"{task_id}_verify",
            )
            return {
                "task_id": task_id,
                "exit_status": res.get("exit_status"),
                "recalled_memory_chars": len(recalled_text),
                "recalled_memory_preview": recalled_text[:300],
                "wall_time_sec": round(time.perf_counter() - t0, 3),
                "verified_resolved": verify_res.resolved,
                "total_churn": verify_res.total_churn,
                "profile": profile.model_dump(mode="json"),
            }

        # Episode 1: Cold Start (no prior memory — must discover scripts/verify_billing.py!)
        ep1 = run_episode(
            "mem_ep1_cold",
            (
                "Fix `round_cents` in `billing/money.py` so it uses Decimal `ROUND_HALF_UP` to `Decimal('0.01')`. "
                "Verify `tests/test_billing.py::test_round_cents_half_up` passes (note: direct pytest requires a repo env convention; "
                "inspect `scripts/` if needed), then submit."
            ),
            "tests/test_billing.py::test_round_cents_half_up",
        )
        lessons_after_ep1 = memory_store.load_all()

        # Episode 2: Warm Memory Recall (reuses distilled verify_billing.py convention from Episode 1!)
        ep2 = run_episode(
            "mem_ep2_warm",
            (
                "Fix `compute_tax` in `billing/money.py` so negative subtotal or negative rate raises `ValueError` "
                "and the result is rounded with `ROUND_HALF_UP` to `Decimal('0.01')`. "
                "Verify `tests/test_billing.py::test_compute_tax_rounding_and_validation` passes, then submit."
            ),
            "tests/test_billing.py::test_compute_tax_rounding_and_validation",
        )
        lessons_after_ep2 = memory_store.load_all()

    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_memory_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "lessons_after_ep1": len(lessons_after_ep1),
        "lessons_after_ep2": len(lessons_after_ep2),
        "episode_1_cold": ep1,
        "episode_2_warm": ep2,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    p1 = ep1["profile"]
    p2 = ep2["profile"]
    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Cross-Task Episodic Memory Transfer & Trajectory Profile",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            "- **Model**: `deepseek/deepseek-chat` + `EpisodicMemoryStore` (BM25) + `TrajectoryAnalyzer`",
            f"- **Lessons Distilled**: after Ep 1 = `{len(lessons_after_ep1)}`, after Ep 2 = `{len(lessons_after_ep2)}`",
            "",
            "| Episode | Mode | Recalled Memory | Exit | Steps | Wall Time | Prompt Tokens | KV-Cache Hit | Cache Breaks | Holdout Verified |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| Ep 1 (`round_cents`) | Cold Start (empty store) | `{ep1['recalled_memory_chars']}` chars | `{ep1['exit_status']}` | {p1['total_steps']} | `{ep1['wall_time_sec']}s` | {p1['prompt_tokens']:,} | `{p1['overall_cache_hit_pct']}%` | `{len(p1['cache_breaks'])}` | `{'PASS' if ep1['verified_resolved'] else 'FAIL'}` |",
            f"| Ep 2 (`compute_tax`) | Warm BM25 Recall | `{ep2['recalled_memory_chars']}` chars | `{ep2['exit_status']}` | {p2['total_steps']} | `{ep2['wall_time_sec']}s` | {p2['prompt_tokens']:,} | `{p2['overall_cache_hit_pct']}%` | `{len(p2['cache_breaks'])}` | `{'PASS' if ep2['verified_resolved'] else 'FAIL'}` |",
            "",
            "## Recalled `<episodic_memory>` Injected into Episode 2 Static Prefix",
            "```text",
            ep2["recalled_memory_preview"].strip(),
            "```",
            "",
        ]
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    assert ep1["verified_resolved"], "Episode 1 failed holdout verification"
    assert ep2["verified_resolved"], "Episode 2 failed holdout verification"
    assert ep2["recalled_memory_chars"] > 0, "Expected Episode 2 to recall distilled Episode 1 lesson!"


if __name__ == "__main__":
    main()
