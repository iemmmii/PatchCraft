from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft.agents import BestOfNSolver, CandidateStrategy, PatchCraftAgent
from patchcraft.environments import LocalWorkspaceEnvironment
from patchcraft.eval import HoldoutPatchVerifier


def _init_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft"], cwd=str(repo_dir), check=True)
    (repo_dir / "pricing.py").write_text(
        "def apply_discount(price: float, percent: float) -> float:\n    return price + (price * percent / 100.0)\n",
        encoding="utf-8",
    )
    (repo_dir / "test_pricing.py").write_text(
        "from pricing import apply_discount\n\ndef test_basic_discount():\n    assert apply_discount(100.0, 10.0) == 90.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial buggy pricing"], cwd=str(repo_dir), check=True, capture_output=True)


def _python_env() -> dict[str, str]:
    scripts_dir = str(Path(sys.executable).resolve().parent)
    return {"PATH": f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}"}


def test_holdout_patch_verifier_blocks_test_tampering_and_verifies_holdout_tests(tmp_path: Path) -> None:
    repo_dir = tmp_path / "pricing_repo"
    _init_repo(repo_dir)
    verifier = HoldoutPatchVerifier(worktree_base_dir=tmp_path / "wt_verify")

    # 1. Tampering patch that edits test_pricing.py instead of fixing pricing.py -> rejected immediately!
    cheat_patch = (
        "diff --git a/test_pricing.py b/test_pricing.py\n"
        "--- a/test_pricing.py\n"
        "+++ b/test_pricing.py\n"
        "@@ -1,4 +1,4 @@\n"
        " from pricing import apply_discount\n"
        " \n"
        " def test_basic_discount():\n"
        "-    assert apply_discount(100.0, 10.0) == 90.0\n"
        "+    assert apply_discount(100.0, 10.0) == 110.0\n"
    )
    cheat_res = verifier.verify(
        repo_dir,
        cheat_patch,
        verify_command=f'"{sys.executable}" -m pytest -q',
        disallow_test_edits=True,
    )
    assert cheat_res.resolved is False
    assert "test_pricing.py" in cheat_res.disallowed_test_edits

    # 2. Clean surgical fix + hidden holdout test patch (clamping percent > 100 or testing another case)
    good_patch = (
        "diff --git a/pricing.py b/pricing.py\n"
        "--- a/pricing.py\n"
        "+++ b/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def apply_discount(price: float, percent: float) -> float:\n"
        "-    return price + (price * percent / 100.0)\n"
        "+    return price - (price * percent / 100.0)\n"
    )
    holdout_patch = (
        "diff --git a/test_pricing.py b/test_pricing.py\n"
        "--- a/test_pricing.py\n"
        "+++ b/test_pricing.py\n"
        "@@ -2,3 +2,6 @@\n"
        " \n"
        " def test_basic_discount():\n"
        "     assert apply_discount(100.0, 10.0) == 90.0\n"
        "+\n"
        "+def test_holdout_half_off():\n"
        "+    assert apply_discount(250.0, 50.0) == 125.0\n"
    )
    good_res = verifier.verify(
        repo_dir,
        good_patch,
        verify_command=f'"{sys.executable}" -m pytest -q',
        holdout_test_patch=holdout_patch,
        disallow_test_edits=True,
        env=_python_env(),
    )
    assert good_res.resolved is True
    assert good_res.patch_applies_cleanly is True
    assert good_res.touched_files == ["pricing.py"]
    assert good_res.diff_added_lines == 1
    assert good_res.diff_deleted_lines == 1
    assert good_res.total_churn == 2
    # Main repo remains completely clean
    assert "price +" in (repo_dir / "pricing.py").read_text(encoding="utf-8")


def test_best_of_n_solver_runs_parallel_worktrees_and_picks_minimal_verified_winner(tmp_path: Path) -> None:
    repo_dir = tmp_path / "best_of_n_repo"
    _init_repo(repo_dir)

    strategies = [
        CandidateStrategy(name="broken_fix"),
        CandidateStrategy(name="verbose_fix"),
        CandidateStrategy(name="surgical_fix"),
    ]

    def agent_factory(wt_path: Path, strategy: CandidateStrategy) -> PatchCraftAgent:
        if strategy.name == "broken_fix":
            cmd = f'"{sys.executable}" -c "open(\'pricing.py\',\'w\').write(\'def apply_discount(price, percent):\\n    return price * 2\\n\')"'
        elif strategy.name == "verbose_fix":
            cmd = (
                f'"{sys.executable}" -c "'
                "open('pricing.py','w').write("
                "'# verbose helper\\n# extra line 1\\n# extra line 2\\n# extra line 3\\n"
                "def _calc(p, pct):\\n    return p * pct / 100.0\\n\\n"
                "def apply_discount(price: float, percent: float) -> float:\\n    return price - _calc(price, percent)\\n')"
                '"'
            )
        else:
            cmd = (
                f'"{sys.executable}" -c "'
                "s = open('pricing.py').read().replace('price +', 'price -'); open('pricing.py','w').write(s)"
                '"'
            )

        model = DeterministicModel(
            outputs=[
                make_output(f"Apply {strategy.name}", [{"command": cmd}]),
                make_output("Submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDone"}]),
            ]
        )
        env = LocalWorkspaceEnvironment(cwd=str(wt_path), timeout=30, env=_python_env())
        return PatchCraftAgent(
            model=model,
            env=env,
            task_id=f"task_{strategy.name}",
            enable_repo_map=False,
            system_template="You are PatchCraft.",
            instance_template="{{ task }}",
        )

    solver = BestOfNSolver(worktree_base_dir=tmp_path / "bon_worktrees")
    result = solver.solve(
        repo_dir,
        "Fix apply_discount subtraction bug in pricing.py",
        verify_command=f'"{sys.executable}" -m pytest -q',
        agent_factory=agent_factory,
        strategies=strategies,
        max_workers=3,
        disallow_test_edits=True,
        verify_env=_python_env(),
    )

    assert result.resolved is True
    assert len(result.candidates) == 3
    assert result.winner is not None
    # Surgical fix (+1/-1 = churn 2) MUST beat both broken_fix (failed) and verbose_fix (higher churn)!
    assert result.winner.strategy_name == "surgical_fix"
    assert result.winner.verification.resolved is True
    assert result.winner.verification.total_churn == 2
    assert "-    return price + (price * percent / 100.0)" in result.winner.patch
    assert "+    return price - (price * percent / 100.0)" in result.winner.patch

    # Primary repo untouched & zero orphan worktrees
    assert "price +" in (repo_dir / "pricing.py").read_text(encoding="utf-8")
    wt_list = subprocess.run(["git", "worktree", "list"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    assert "cand_" not in wt_list.stdout
