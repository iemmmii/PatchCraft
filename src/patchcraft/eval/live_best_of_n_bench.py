"""Live DeepSeek Best-of-N Parallel Worktree Evaluation with SWE-bench-style Holdout Verification.

Runs BestOfNSolver with 2 diverse live DeepSeek candidates in parallel isolated Git worktrees
on a realistic multi-bug Python repository containing hidden holdout edge-case tests, then
archives a reproducible Markdown + JSON empirical report under `docs/eval_runs/deepseek_best_of_n/`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import dotenv
import litellm

from minisweagent.models.litellm_model import LitellmModel
from patchcraft.agents import BestOfNSolver, CandidateStrategy, PatchCraftAgent
from patchcraft.environments import LocalWorkspaceEnvironment
from patchcraft.eval import HoldoutPatchVerifier


def _build_multi_bug_repo(repo_dir: Path) -> str:
    """Create a realistic rate-limiter + ledger service with 3 interacting bugs and hidden holdout tests."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "quota_ledger.py").write_text(
        '''from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TenantQuotaLedger:
    """Tracks per-tenant token balance and sliding-window request timestamps."""

    default_budget: int
    window_seconds: float = 60.0
    max_requests_per_window: int = 5
    _balances: dict[str, int] = field(default_factory=dict)
    _requests: dict[str, list[float]] = field(default_factory=dict)

    def get_balance(self, tenant_id: str) -> int:
        return self._balances.get(tenant_id, self.default_budget)

    def allow_request(self, tenant_id: str, now: float) -> bool:
        # BUG 1: Uses `>` instead of `>=`, so timestamps older than or equal to (now - window) leak
        # BUG 2: Appends timestamp even when rejected, starving future valid requests!
        history = self._requests.setdefault(tenant_id, [])
        cutoff = now - self.window_seconds
        history[:] = [ts for ts in history if ts >= cutoff]
        history.append(now)
        if len(history) > self.max_requests_per_window:
            return False
        return True

    def charge_tokens(self, tenant_id: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> int:
        # BUG 3: Negative token inputs are not rejected, and cached_tokens is subtracted twice
        # instead of charging total_tokens = prompt_tokens + completion_tokens (capped at remaining balance >= 0).
        current = self.get_balance(tenant_id)
        billable = prompt_tokens + completion_tokens - cached_tokens
        remaining = current - billable
        self._balances[tenant_id] = remaining
        return remaining
''',
        encoding="utf-8",
    )

    (repo_dir / "test_quota_ledger.py").write_text(
        '''from quota_ledger import TenantQuotaLedger


def test_rejected_requests_do_not_consume_rate_limit_slots() -> None:
    ledger = TenantQuotaLedger(default_budget=1000, window_seconds=10.0, max_requests_per_window=2)
    assert ledger.allow_request("t1", 100.0) is True
    assert ledger.allow_request("t1", 101.0) is True
    # Rejected burst at t=102 should NOT be recorded in history
    assert ledger.allow_request("t1", 102.0) is False
    assert ledger.allow_request("t1", 103.0) is False
    # At t=111, both t=100 and t=101 expired; if rejected requests were leaked, this fails!
    assert ledger.allow_request("t1", 111.0) is True


def test_charge_tokens_bills_full_prompt_plus_completion() -> None:
    ledger = TenantQuotaLedger(default_budget=1000)
    remaining = ledger.charge_tokens("t1", prompt_tokens=300, completion_tokens=100, cached_tokens=200)
    assert remaining == 600
''',
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial quota ledger"], cwd=str(repo_dir), check=True, capture_output=True)

    # Hidden SWE-bench-style holdout test patch (generated cleanly as a standalone holdout test file)
    holdout_file = repo_dir / "test_holdout_quota_ledger.py"
    holdout_file.write_text(
        '''import pytest
from quota_ledger import TenantQuotaLedger


def test_holdout_boundary_window_and_negative_validation() -> None:
    ledger = TenantQuotaLedger(default_budget=500, window_seconds=10.0, max_requests_per_window=2)
    assert ledger.allow_request("t2", 100.0) is True
    assert ledger.allow_request("t2", 105.0) is True
    # Exactly at t=110.0 (now - window == 100.0), timestamp 100.0 MUST have expired!
    assert ledger.allow_request("t2", 110.0) is True
    # Negative token counts must raise ValueError and balance must floor at 0
    with pytest.raises(ValueError):
        ledger.charge_tokens("t2", prompt_tokens=-10, completion_tokens=5)
    assert ledger.charge_tokens("t2", prompt_tokens=400, completion_tokens=300) == 0
''',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "test_holdout_quota_ledger.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "test_holdout_quota_ledger.py"],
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

    strategies = [
        CandidateStrategy(
            name="direct_surgical",
            prompt_suffix="\nMake the smallest clean surgical edit to quota_ledger.py without modifying test files.",
            temperature=0.0,
        ),
        CandidateStrategy(
            name="edge_case_audit",
            prompt_suffix=(
                "\nCarefully audit exact window expiry boundary (ts > now - window_seconds), "
                "reject negative token arguments with ValueError, floor remaining balance at 0, "
                "and do NOT edit test files."
            ),
            temperature=0.25,
        ),
    ]

    task_prompt = (
        "Fix all bugs in `quota_ledger.py`:\n"
        "1. Rejected rate-limit requests must NOT consume slots, and timestamps older than OR equal to "
        "`now - window_seconds` must expire cleanly.\n"
        "2. `charge_tokens` must bill full `prompt_tokens + completion_tokens` (cached_tokens is telemetry only), "
        "reject negative token arguments with `ValueError`, and floor remaining balance at `0`.\n"
        "3. Do NOT modify `test_quota_ledger.py`. Verify with `python -m pytest -q` and submit via "
        "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
    )

    with tempfile.TemporaryDirectory(prefix="pc_live_bon_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo_dir = tmp / "quota_repo"
        holdout_patch = _build_multi_bug_repo(repo_dir)

        def agent_factory(wt_path: Path, strategy: CandidateStrategy) -> PatchCraftAgent:
            model = LitellmModel(
                model_name="deepseek/deepseek-chat",
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={"api_key": api_key, "temperature": strategy.temperature},
            )
            env = LocalWorkspaceEnvironment(cwd=str(wt_path), timeout=30, env=py_env)
            return PatchCraftAgent(
                model=model,
                env=env,
                task_id=f"live_bon_{strategy.name}",
                step_limit=8,
                cost_limit=0.25,
                enable_repo_map=False,
                workspace_root_for_editor=str(wt_path),
                system_template=(
                    "You are PatchCraft. Inspect quota_ledger.py, apply a clean fix, run `python -m pytest -q`, "
                    "and finish with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )

        solver = BestOfNSolver(
            verifier=HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt"),
            worktree_base_dir=tmp / "cand_wt",
        )
        res = solver.solve(
            repo_dir,
            task_prompt,
            verify_command=f'"{sys.executable}" -m pytest -q',
            agent_factory=agent_factory,
            strategies=strategies,
            max_workers=2,
            holdout_test_patch=holdout_patch,
            disallow_test_edits=True,
            verify_env=py_env,
        )

    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_best_of_n"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "resolved": res.resolved,
        "winner_strategy": res.winner.strategy_name if res.winner else None,
        "wall_time_sec": res.wall_time_sec,
        "candidates": [c.model_dump(mode="json") for c in res.candidates],
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# PatchCraft Live DeepSeek Best-of-N + Holdout Verification Report",
        "",
        f"- **Measured At**: `{payload['timestamp']}`",
        "- **Model**: `deepseek/deepseek-chat` (2 parallel isolated Git Worktrees)",
        f"- **Wall Time**: `{res.wall_time_sec}s` | **Overall Resolved (Hidden Holdout Tests)**: `{res.resolved}`",
        f"- **Selected Winner**: `{payload['winner_strategy']}`",
        "",
        "| Candidate Strategy | Exit Status | Steps | Holdout Resolved | Patch Clean | Diff Churn (lines) | Ranking Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in res.candidates:
        lines.append(
            f"| `{c.strategy_name}` | `{c.exit_status}` | {c.steps_used} | "
            f"{'PASS' if c.verification.resolved else 'FAIL'} | "
            f"{c.verification.patch_applies_cleanly} | {c.verification.total_churn} | **{c.score}** |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    assert res.resolved, "Expected BestOfNSolver to resolve hidden holdout tests!"


if __name__ == "__main__":
    main()
