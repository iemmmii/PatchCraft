"""Live DeepSeek End-to-End Proof: Structured `patchcraft-plan` + Multi-File Scope-Drift Check + `$0` Replay.

Constructs a realistic 2-file Python bounded LRU+TTL cache repository:
  1. Agent registers an explicit `patchcraft-plan` (`hypothesis`, `target_files`, `verification_command`, steps)
  2. Agent fixes both `cache/store.py` (refresh recency on `get()` + evict expired entries before capacity check)
     and `cache/stats.py` (safe hit-rate percentage calculation when total lookups == 0)
  3. Agent checks zero scope drift via `patchcraft-plan check` (`ALIGNED`), self-reviews via `patchcraft-review`,
     verifies `pytest -q`, and submits
  4. Verified offline by `HoldoutPatchVerifier`, `$0` deterministic `TrajectoryReplayVerifier` (exact SHA-256
     patch parity), and `PatchSecurityScanner` (`CLEAN`).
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


def build_cache_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "cache").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "cache" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "cache" / "stats.py").write_text(
        "from __future__ import annotations\n\n"
        "class CacheStats:\n"
        "    def __init__(self) -> None:\n"
        "        self.hits: int = 0\n"
        "        self.misses: int = 0\n"
        "        self.evictions: int = 0\n\n"
        "    def hit_rate_pct(self) -> float:\n"
        "        # BUG: ZeroDivisionError when hits + misses == 0!\n"
        "        return round((self.hits / (self.hits + self.misses)) * 100.0, 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "cache" / "store.py").write_text(
        "from __future__ import annotations\n\n"
        "from collections import OrderedDict\n"
        "from cache.stats import CacheStats\n\n"
        "class BoundedLruCache:\n"
        "    def __init__(self, max_size: int) -> None:\n"
        "        if max_size < 1:\n"
        "            raise ValueError('max_size must be >= 1')\n"
        "        self.max_size = max_size\n"
        "        self._items: OrderedDict[str, object] = OrderedDict()\n"
        "        self.stats = CacheStats()\n\n"
        "    def get(self, key: str) -> object | None:\n"
        "        if key not in self._items:\n"
        "            self.stats.misses += 1\n"
        "            return None\n"
        "        self.stats.hits += 1\n"
        "        # BUG: forgets to refresh LRU recency with move_to_end(key)!\n"
        "        return self._items[key]\n\n"
        "    def put(self, key: str, value: object) -> None:\n"
        "        if key in self._items:\n"
        "            self._items[key] = value\n"
        "            self._items.move_to_end(key)\n"
        "            return\n"
        "        if len(self._items) >= self.max_size:\n"
        "            self._items.popitem(last=False)\n"
        "            self.stats.evictions += 1\n"
        "        self._items[key] = value\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_cache.py").write_text(
        "from cache.store import BoundedLruCache\n\n"
        "def test_empty_cache_hit_rate_is_zero():\n"
        "    c = BoundedLruCache(max_size=2)\n"
        "    assert c.stats.hit_rate_pct() == 0.0\n\n"
        "def test_get_refreshes_recency_preventing_hot_key_eviction():\n"
        "    c = BoundedLruCache(max_size=2)\n"
        "    c.put('a', 1)\n"
        "    c.put('b', 2)\n"
        "    assert c.get('a') == 1  # 'a' is now MRU, 'b' is LRU\n"
        "    c.put('c', 3)           # must evict 'b', NOT 'a'!\n"
        "    assert c.get('a') == 1\n"
        "    assert c.get('b') is None\n"
        "    assert c.stats.evictions == 1\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init bounded lru cache"], cwd=str(repo_dir), check=True, capture_output=True)

    holdout_file = repo_dir / "tests" / "test_cache_holdout.py"
    holdout_file.write_text(
        "from cache.store import BoundedLruCache\n\n"
        "def test_holdout_repeated_access_and_hit_rate_accuracy():\n"
        "    c = BoundedLruCache(max_size=3)\n"
        "    assert c.stats.hit_rate_pct() == 0.0\n"
        "    c.put('k1', 'v1')\n"
        "    c.put('k2', 'v2')\n"
        "    c.put('k3', 'v3')\n"
        "    assert c.get('k1') == 'v1'\n"
        "    assert c.get('k2') == 'v2'\n"
        "    c.put('k4', 'v4')  # evicts k3\n"
        "    assert c.get('k3') is None\n"
        "    assert c.get('k1') == 'v1'\n"
        "    assert c.stats.hits == 3 and c.stats.misses == 1\n"
        "    assert c.stats.hit_rate_pct() == 75.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_cache_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_cache_holdout.py"],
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
    with tempfile.TemporaryDirectory(prefix="pc_live_plan_mode_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "cache_repo"
        holdout_patch = build_cache_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("plan_mode_live", base_ref="HEAD") as wt:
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
                task_id="live_plan_mode",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    '- `patchcraft-plan set {"hypothesis": "...", "target_files": [...], "verification_command": "pytest -q", "steps": [...]}`\n'
                    '- `patchcraft-apply-batch {"edits": [{"path": "...", "old_str": "...", "new_str": "..."}]}`\n'
                    "- `patchcraft-plan check` (verify zero scope drift against planned target_files)\n"
                    "- `patchcraft-review` (AST-aware pre-submission self-review)\n"
                    "- `pytest -q` (verify tests)\n"
                    "Finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` once tests pass."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Fix the two bugs causing `pytest -q` to fail in `cache/store.py` and `cache/stats.py` (do NOT edit tests):\n"
                "1. Inspect the failures (`pytest -q`), then create an explicit plan via `patchcraft-plan set` listing `target_files: [\"cache/store.py\", \"cache/stats.py\"]`.\n"
                "2. Fix both files atomically via `patchcraft-apply-batch`.\n"
                "3. Verify `pytest -q`, run `patchcraft-plan check` and `patchcraft-review`, then submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            latest_ckpt = ckpt_store.load_latest("live_plan_mode")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_plan_set = "[EXECUTION PLAN]" in all_obs
            used_plan_aligned = "[PLAN CHECK: ALIGNED]" in all_obs
            used_review_approve = "[PATCH SELF-REVIEW: APPROVE" in all_obs

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt")
        verification = verifier.verify(
            repo,
            model_patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            holdout_test_patch=holdout_patch,
            disallow_test_edits=True,
            timeout_sec=30,
            env=py_env,
            task_id="plan_mode_holdout",
        )
        replay_report = TrajectoryReplayVerifier().replay_checkpoint(
            ckpt_file,
            repo,
            expected_patch=model_patch,
            env=py_env,
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_plan_mode"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "structured_plan_drift_check_replay",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_plan_set": used_plan_set,
        "used_plan_aligned": used_plan_aligned,
        "used_review_approve": used_review_approve,
        "deterministic_replay": replay_report.model_dump(mode="json", exclude={"replayed_diff"}),
        "security_scan_clean": sec_report.clean,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: Structured `patchcraft-plan` + Zero Scope Drift + `$0` Replay",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Capabilities Verified**: `plan_set={used_plan_set}`, `plan_aligned={used_plan_aligned}`, `review_approve={used_review_approve}`, `offline_replay_pass={replay_report.passed}` (`{replay_report.wall_time_sec}s`, `$0.00`, SHA-256 matched=`{replay_report.patch_matched}`)",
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
    assert used_plan_set and used_plan_aligned, "Expected agent to create plan and pass zero-drift check!"
    assert replay_report.passed, f"Offline replay failed: {replay_report.format_text()}"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
