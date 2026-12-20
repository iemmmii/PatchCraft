from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.environments.worktree import GitWorktreeManager
from patchcraft.eval.verifier import HoldoutPatchVerifier, PatchVerificationResult


class CandidateStrategy(BaseModel):
    """Strategy prompt & sampling parameters for a single Best-of-N candidate worker."""

    name: str = Field(min_length=1)
    prompt_suffix: str = ""
    temperature: float = 0.0


DEFAULT_BEST_OF_N_STRATEGIES: list[CandidateStrategy] = [
    CandidateStrategy(
        name="direct_surgical",
        prompt_suffix="\nFocus on the smallest surgical fix directly targeting the root cause.",
        temperature=0.0,
    ),
    CandidateStrategy(
        name="reproduce_first",
        prompt_suffix="\nFirst reproduce the exact failure via targeted test execution, then implement a clean fix.",
        temperature=0.2,
    ),
    CandidateStrategy(
        name="edge_case_audit",
        prompt_suffix="\nAudit boundary conditions, concurrency/state invariants, and regressions before finalizing.",
        temperature=0.35,
    ),
]


class CandidateOutcome(BaseModel):
    candidate_id: str
    strategy_name: str
    exit_status: str
    steps_used: int = 0
    cost_usd: float = 0.0
    patch: str = ""
    verification: PatchVerificationResult
    score: float = 0.0


class BestOfNResult(BaseModel):
    resolved: bool
    winner: CandidateOutcome | None = None
    candidates: list[CandidateOutcome] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    wall_time_sec: float = 0.0


def score_candidate(outcome: CandidateOutcome) -> float:
    """Deterministic ranking score: verified resolution >> clean apply >> minimal diff churn >> fewer steps."""
    score = 0.0
    if outcome.verification.resolved:
        score += 10_000.0
    if outcome.verification.patch_applies_cleanly and outcome.patch.strip():
        score += 100.0
    if outcome.verification.disallowed_test_edits:
        score -= 5_000.0
    score -= min(outcome.verification.total_churn, 500) * 1.0
    score -= min(outcome.steps_used, 100) * 0.5
    return round(score, 3)


class BestOfNSolver:
    """Test-Time Scaling parallel solver running N isolated Git Worktree agents and selecting the verified winner."""

    def __init__(
        self,
        *,
        verifier: HoldoutPatchVerifier | None = None,
        worktree_base_dir: Path | str | None = None,
    ) -> None:
        self.worktree_base_dir = Path(worktree_base_dir).resolve() if worktree_base_dir else None
        self.verifier = verifier or HoldoutPatchVerifier(worktree_base_dir=self.worktree_base_dir)

    def solve(
        self,
        repo_root: Path | str,
        task: str,
        *,
        verify_command: str,
        agent_factory: Callable[[Path, CandidateStrategy], Any],
        strategies: list[CandidateStrategy] | None = None,
        max_workers: int = 3,
        base_ref: str = "HEAD",
        holdout_test_patch: str = "",
        disallow_test_edits: bool = True,
        verify_env: dict[str, str] | None = None,
    ) -> BestOfNResult:
        started = time.perf_counter()
        active_strategies = list(strategies or DEFAULT_BEST_OF_N_STRATEGIES)
        manager = GitWorktreeManager(repo_root, worktree_base_dir=self.worktree_base_dir)

        def _run_candidate(idx: int, strategy: CandidateStrategy) -> CandidateOutcome:
            cand_id = f"cand_{idx + 1}_{strategy.name}"
            patch = ""
            exit_status = "Error"
            steps_used = 0
            cost_usd = 0.0
            try:
                with manager.session(cand_id, base_ref=base_ref) as wt:
                    agent = agent_factory(wt.worktree_path, strategy)
                    run_info = agent.run(f"{task}{strategy.prompt_suffix}".strip())
                    exit_status = str(run_info.get("exit_status", "Unknown"))
                    steps_used = int(getattr(agent, "n_calls", 0))
                    cost_usd = float(getattr(agent, "cost", 0.0))
                    patch = manager.export_patch(wt.worktree_path)
            except Exception as exc:
                exit_status = f"Exception:{type(exc).__name__}"
                verification = PatchVerificationResult(
                    resolved=False,
                    patch_applies_cleanly=False,
                    error=str(exc),
                )
                outcome = CandidateOutcome(
                    candidate_id=cand_id,
                    strategy_name=strategy.name,
                    exit_status=exit_status,
                    steps_used=steps_used,
                    cost_usd=cost_usd,
                    patch=patch,
                    verification=verification,
                )
                outcome.score = score_candidate(outcome)
                return outcome

            verification = self.verifier.verify(
                repo_root,
                patch,
                verify_command=verify_command,
                base_ref=base_ref,
                holdout_test_patch=holdout_test_patch,
                disallow_test_edits=disallow_test_edits,
                env=verify_env,
                task_id=cand_id,
            )
            outcome = CandidateOutcome(
                candidate_id=cand_id,
                strategy_name=strategy.name,
                exit_status=exit_status,
                steps_used=steps_used,
                cost_usd=cost_usd,
                patch=patch,
                verification=verification,
            )
            outcome.score = score_candidate(outcome)
            return outcome

        outcomes: list[CandidateOutcome] = []
        worker_count = max(1, min(max_workers, len(active_strategies)))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {pool.submit(_run_candidate, i, strat): i for i, strat in enumerate(active_strategies)}
            for fut in as_completed(futures):
                outcomes.append(fut.result())

        outcomes.sort(key=lambda c: (-c.score, c.candidate_id))
        winner = outcomes[0] if outcomes else None
        total_cost = round(sum(c.cost_usd for c in outcomes), 6)
        elapsed = round(time.perf_counter() - started, 3)

        return BestOfNResult(
            resolved=bool(winner and winner.verification.resolved),
            winner=winner,
            candidates=outcomes,
            total_cost_usd=total_cost,
            wall_time_sec=elapsed,
        )
