"""Live DeepSeek End-to-End Proof: AST-Aware `patchcraft-grep` + `CostAwareModelRouter` (adaptive_turn).

Constructs a realistic multi-file lease coordinator repository where the user's bug report references
ONLY a production error code (`ERR_LEASE_FENCE_MISMATCH`) rather than any file or symbol name:
  1. `CostAwareModelRouter(mode="adaptive_turn")` starts discovery on `fast_model`
  2. Agent uses `patchcraft-grep ERR_LEASE_FENCE_MISMATCH` to jump directly to the exact file,
     line, and enclosing Tree-sitter AST symbol (`LeaseCoordinator.release`)
  3. On test failure (`returncode != 0`), `CostAwareModelRouter` automatically escalates to
     `primary_model` (`error_or_guard_escalation`) to apply a surgical fix via `patchcraft-edit`
  4. `HoldoutPatchVerifier` verifies the exported diff against hidden edge-case tests with
     0 disallowed test edits and clean `PatchSecurityScanner` audit.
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
from patchcraft.agents import ModelRouterConfig, PatchCraftAgent
from patchcraft.checkpoint import LocalFileCheckpointStore
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.eval import HoldoutPatchVerifier, TrajectoryAnalyzer
from patchcraft.guards import PatchSecurityScanner, SubmissionGuardConfig


def build_lease_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "coord").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "coord" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "coord" / "errors.py").write_text(
        'class LeaseFenceError(RuntimeError):\n    code = "ERR_LEASE_FENCE_MISMATCH"\n',
        encoding="utf-8",
    )
    padding = "\n".join(f"METRIC_BUCKET_{i} = {i}" for i in range(45))
    (repo_dir / "coord" / "locks.py").write_text(
        f"from __future__ import annotations\n\n"
        f"from dataclasses import dataclass\n"
        f"from coord.errors import LeaseFenceError\n\n"
        f"{padding}\n\n"
        f"@dataclass\n"
        f"class LeaseRecord:\n"
        f"    owner: str\n"
        f"    fence_token: int\n"
        f"    expires_at: float\n\n"
        f"class LeaseCoordinator:\n"
        f"    def __init__(self) -> None:\n"
        f"        self._leases: dict[str, LeaseRecord] = {{}}\n"
        f"        self._next_token: int = 0\n\n"
        f"    def acquire(self, key: str, owner: str, now_sec: float, ttl_sec: float) -> LeaseRecord | None:\n"
        f"        cur = self._leases.get(key)\n"
        f"        if cur is not None and cur.expires_at > now_sec:\n"
        f"            return None\n"
        f"        self._next_token += 1\n"
        f"        rec = LeaseRecord(owner=owner, fence_token=self._next_token, expires_at=now_sec + ttl_sec)\n"
        f"        self._leases[key] = rec\n"
        f"        return rec\n\n"
        f"    def release(self, key: str, owner: str, fence_token: int) -> bool:\n"
        f"        cur = self._leases.get(key)\n"
        f"        if cur is None:\n"
        f"            return False\n"
        f"        # BUG: checks only owner OR token instead of BOTH owner AND fence_token,\n"
        f"        # allowing a stale zombie owner to delete a newer lease!\n"
        f"        if cur.owner != owner and cur.fence_token != fence_token:\n"
        f"            raise LeaseFenceError(f'ERR_LEASE_FENCE_MISMATCH: expected={{cur.owner}}#{{cur.fence_token}}')\n"
        f"        del self._leases[key]\n"
        f"        return True\n",
        encoding="utf-8",
    )
    (repo_dir / "coord" / "audit.py").write_text(
        "def format_audit_entry(key: str, action: str) -> str:\n    return f'{key}:{action}'\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_locks.py").write_text(
        "import pytest\n"
        "from coord.errors import LeaseFenceError\n"
        "from coord.locks import LeaseCoordinator\n\n"
        "def test_stale_owner_same_name_cannot_release_newer_fence_token():\n"
        "    coord = LeaseCoordinator()\n"
        "    first = coord.acquire('job-1', 'worker-a', now_sec=0.0, ttl_sec=5.0)\n"
        "    assert first is not None\n"
        "    # After lease expires, same worker-a re-acquires with fence_token=2\n"
        "    second = coord.acquire('job-1', 'worker-a', now_sec=10.0, ttl_sec=5.0)\n"
        "    assert second is not None and second.fence_token > first.fence_token\n"
        "    # Stale GC-paused goroutine with old fence_token=1 MUST fail with LeaseFenceError!\n"
        "    with pytest.raises(LeaseFenceError, match='ERR_LEASE_FENCE_MISMATCH'):\n"
        "        coord.release('job-1', 'worker-a', first.fence_token)\n"
        "    # Active lease must still be held so legitimate holder can release it cleanly\n"
        "    assert coord.release('job-1', 'worker-a', second.fence_token) is True\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init lease coordinator"], cwd=str(repo_dir), check=True, capture_output=True)

    # Hidden holdout test: different owner presenting matching fence_token must also be rejected!
    holdout_file = repo_dir / "tests" / "test_locks_holdout.py"
    holdout_file.write_text(
        "import pytest\n"
        "from coord.errors import LeaseFenceError\n"
        "from coord.locks import LeaseCoordinator\n\n"
        "def test_wrong_owner_with_guessed_token_is_rejected_and_lease_preserved():\n"
        "    coord = LeaseCoordinator()\n"
        "    lease = coord.acquire('job-9', 'worker-alpha', now_sec=0.0, ttl_sec=30.0)\n"
        "    assert lease is not None\n"
        "    with pytest.raises(LeaseFenceError, match='ERR_LEASE_FENCE_MISMATCH'):\n"
        "        coord.release('job-9', 'worker-impostor', lease.fence_token)\n"
        "    assert coord.acquire('job-9', 'worker-beta', now_sec=1.0, ttl_sec=30.0) is None\n"
        "    assert coord.release('job-9', 'worker-alpha', lease.fence_token) is True\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_locks_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_locks_holdout.py"],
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
    with tempfile.TemporaryDirectory(prefix="pc_live_router_grep_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "lease_repo"
        holdout_patch = build_lease_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("router_grep_live", base_ref="HEAD") as wt:
            primary_model = LitellmModel(
                model_name="deepseek/deepseek-chat",
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={"api_key": api_key, "temperature": 0.0},
            )
            fast_model = LitellmModel(
                model_name="deepseek/deepseek-chat",
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={"api_key": api_key, "temperature": 0.0},
            )
            exec_env = LocalWorkspaceEnvironment(cwd=str(wt.worktree_path), timeout=30, env=py_env)
            agent = PatchCraftAgent(
                model=primary_model,
                fast_model=fast_model,
                env=exec_env,
                checkpoint_store=ckpt_store,
                task_id="live_router_grep",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=False,
                workspace_root_for_editor=str(wt.worktree_path),
                model_router=ModelRouterConfig(mode="adaptive_turn", sticky_primary_after_escalation=True),
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run built-in commands as standalone single-line commands (do NOT chain them with `;` or `&&`):\n"
                    "- `patchcraft-grep <pattern>` (AST-aware workspace grep)\n"
                    "- `patchcraft-read-symbol <Class.method>` (exact AST method slice)\n"
                    '- `patchcraft-edit {"path": "...", "old_str": "...", "new_str": "..."}`\n'
                    "- `pytest -q` (run directly without piping to `tail`)\n"
                    "When tests pass, finish immediately with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as a standalone single-line command."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Production incident: we are seeing sporadic lease corruption around error code "
                "`ERR_LEASE_FENCE_MISMATCH`.\n"
                "1. Start by running `patchcraft-grep ERR_LEASE_FENCE_MISMATCH` to locate the responsible symbol.\n"
                "2. Inspect the symbol with `patchcraft-read-symbol`, reproduce the failure with `pytest -q`, "
                "apply a surgical fix via `patchcraft-edit` (do NOT edit tests), verify `pytest -q`, and submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            latest_ckpt = ckpt_store.load_latest("live_router_grep")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)
            router_stats = agent.model_router.stats() if agent.model_router else {}
            router_decisions = [d.model_dump(mode="json") for d in (agent.model_router.decisions if agent.model_router else [])]
            used_grep = any("patchcraft-grep" in cmd for cmd in agent._executed_commands) or any(
                "GREP CODE" in str(m.get("content", "")) for m in agent.messages
            )

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt")
        verification = verifier.verify(
            repo,
            model_patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            holdout_test_patch=holdout_patch,
            disallow_test_edits=True,
            timeout_sec=30,
            env=py_env,
            task_id="router_grep_holdout",
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_router_grep"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "adaptive_router_ast_grep",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_ast_grep": used_grep,
        "router_stats": router_stats,
        "router_decisions": router_decisions,
        "security_scan_clean": sec_report.clean,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: AST-Aware `patchcraft-grep` + `CostAwareModelRouter`",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **KV-Cache Hit**: `{profile.overall_cache_hit_pct}%` (`{profile.cached_tokens:,}` / `{profile.prompt_tokens:,}` prompt tokens) | **Cache Breaks**: `{len(profile.cache_breaks)}`",
            f"- **Model Routing (`adaptive_turn`)**: `fast_turns={router_stats.get('fast_turns')}`, `primary_turns={router_stats.get('primary_turns')}`, `fast_share={router_stats.get('fast_share_pct')}%`",
            f"- **Holdout Verification**: `{'PASS' if verification.resolved else 'FAIL'}` (churn=`{verification.total_churn}` lines, disallowed_test_edits=`{len(verification.disallowed_test_edits)}`, security=`{'CLEAN' if sec_report.clean else 'ALERT'}`)",
            "",
            "## Routing Decisions",
            "```json",
            json.dumps(router_decisions, indent=2),
            "```",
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
    assert used_grep, "Expected agent to invoke patchcraft-grep!"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
