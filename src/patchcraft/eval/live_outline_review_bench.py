"""Live DeepSeek End-to-End Proof: AST `outline_file` + `SemanticPatchReviewer` + `$0` Deterministic Replay.

Constructs a realistic 220-line Python shipping rate engine where the bug lives inside one method
among many helpers:
  1. Agent runs `patchcraft-outline shipping/rates.py` to inspect ONLY the compact Tree-sitter AST
     skeleton (saving 85%+ lines vs dumping the whole file)
  2. Agent slices ONLY `ShippingRateEngine.calculate_shipping` via `patchcraft-read-symbol`
  3. Agent applies a surgical fix via `patchcraft-edit`, runs `patchcraft-review` (`SemanticPatchReviewer`),
     and verifies `pytest -q`
  4. `HoldoutPatchVerifier` verifies hidden boundary holdout tests + `TrajectoryReplayVerifier` replays
     the saved checkpoint deterministically offline ($0 API cost) verifying exact SHA-256 patch parity!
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


def build_shipping_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "shipping").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "shipping" / "__init__.py").write_text("", encoding="utf-8")

    helper_methods = []
    for i in range(1, 16):
        helper_methods.append(
            f"    def zone_{i}_surcharge(self, base: float) -> float:\n"
            f"        # Regional handling schedule for carrier zone {i}\n"
            f"        # Includes standard fuel & customs lookup table\n"
            f"        factor = 1.0 + ({i} * 0.01)\n"
            f"        adjusted = base * factor\n"
            f"        cap = base + {i * 2}.0\n"
            f"        return round(min(adjusted, cap), 2)\n"
        )

    rates_code = (
        "from __future__ import annotations\n\n"
        "class ShippingRateEngine:\n"
        "    \"\"\"Multi-zone shipping calculator with weight tiers and free-shipping threshold.\"\"\"\n\n"
        "    FREE_SHIPPING_MIN_ORDER = 100.0\n\n"
        + "\n".join(helper_methods)
        + "\n"
        "    def calculate_shipping(self, order_subtotal: float, weight_kg: float, express: bool = False) -> float:\n"
        "        \"\"\"Return shipping fee.\n\n"
        "        Rules:\n"
        "        - Negative subtotal or weight raises ValueError.\n"
        "        - Standard (non-express) orders with order_subtotal >= 100.0 qualify for free shipping (0.0).\n"
        "        - Weight tiers: <= 1.0 kg -> 5.0; <= 5.0 kg -> 12.0; > 5.0 kg -> 12.0 + 2.0 * (weight_kg - 5.0).\n"
        "        - Express shipping adds a flat 15.0 surcharge and does NOT qualify for free shipping.\n"
        "        \"\"\"\n"
        "        if order_subtotal < 0 or weight_kg < 0:\n"
        "            raise ValueError('Subtotal and weight must be non-negative')\n"
        "        # BUG 1: strict `>` misses exact 100.0 threshold; BUG 2: wrongly waives express fee!\n"
        "        if order_subtotal > self.FREE_SHIPPING_MIN_ORDER:\n"
        "            return 0.0\n"
        "        if weight_kg <= 1.0:\n"
        "            base = 5.0\n"
        "        elif weight_kg <= 5.0:\n"
        "            base = 12.0\n"
        "        else:\n"
        "            base = 12.0 + 2.0 * (weight_kg - 5.0)\n"
        "        return round(base + (15.0 if express else 0.0), 2)\n"
    )
    (repo_dir / "shipping" / "rates.py").write_text(rates_code, encoding="utf-8")
    (repo_dir / "tests" / "test_rates.py").write_text(
        "import pytest\n"
        "from shipping.rates import ShippingRateEngine\n\n"
        "def test_exact_free_shipping_threshold_standard():\n"
        "    eng = ShippingRateEngine()\n"
        "    assert eng.calculate_shipping(100.0, 2.0, express=False) == 0.0\n\n"
        "def test_express_order_over_threshold_still_pays_base_plus_express():\n"
        "    eng = ShippingRateEngine()\n"
        "    assert eng.calculate_shipping(150.0, 2.0, express=True) == 27.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init shipping engine"], cwd=str(repo_dir), check=True, capture_output=True)

    # Hidden holdout test covering heavy parcel, boundary 1kg/5kg, express on exact 100, and negative validation
    holdout_file = repo_dir / "tests" / "test_rates_holdout.py"
    holdout_file.write_text(
        "import pytest\n"
        "from shipping.rates import ShippingRateEngine\n\n"
        "def test_holdout_shipping_boundaries_and_validation():\n"
        "    eng = ShippingRateEngine()\n"
        "    assert eng.calculate_shipping(99.99, 1.0, express=False) == 5.0\n"
        "    assert eng.calculate_shipping(100.0, 1.0, express=True) == 20.0\n"
        "    assert eng.calculate_shipping(50.0, 7.5, express=False) == 17.0\n"
        "    assert eng.calculate_shipping(200.0, 7.5, express=True) == 32.0\n"
        "    with pytest.raises(ValueError):\n"
        "        eng.calculate_shipping(-1.0, 1.0)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_rates_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_rates_holdout.py"],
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
    with tempfile.TemporaryDirectory(prefix="pc_live_outline_review_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "shipping_repo"
        holdout_patch = build_shipping_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("outline_review_live", base_ref="HEAD") as wt:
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
                task_id="live_outline_review",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=False,
                workspace_root_for_editor=str(wt.worktree_path),
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    "- `patchcraft-outline <rel_path>` (compact AST file skeleton)\n"
                    "- `patchcraft-read-symbol <Class.method>` (exact AST method slice)\n"
                    '- `patchcraft-edit {"path": "...", "old_str": "...", "new_str": "..."}` (unique-match edit)\n'
                    "- `patchcraft-review` (AST-aware semantic & security self-review)\n"
                    "- `pytest -q` (run tests)\n"
                    "When tests and review pass, finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Fix the failing shipping rate tests in `shipping/rates.py` (do NOT edit test files):\n"
                "1. Inspect the file skeleton with `patchcraft-outline shipping/rates.py`.\n"
                "2. Slice ONLY the target method with `patchcraft-read-symbol ShippingRateEngine.calculate_shipping`.\n"
                "3. Apply a minimal fix via `patchcraft-edit`, verify with `pytest -q`, run `patchcraft-review`, and submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            latest_ckpt = ckpt_store.load_latest("live_outline_review")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_outline = "=== AST OUTLINE: shipping/rates.py" in all_obs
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
            task_id="outline_review_holdout",
        )
        replay_report = TrajectoryReplayVerifier().replay_checkpoint(
            ckpt_file,
            repo,
            expected_patch=model_patch,
            env=py_env,
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_outline_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "ast_outline_semantic_review_replay",
        "exit_status": result.get("exit_status"),
        "wall_time_sec": wall_time,
        "used_outline_file": used_outline,
        "used_semantic_review": used_review,
        "deterministic_replay": replay_report.model_dump(mode="json", exclude={"replayed_diff"}),
        "security_scan_clean": sec_report.clean,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: AST `outline_file` + `SemanticPatchReviewer` + `$0` Replay",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Capabilities Verified**: `outline_file={used_outline}`, `semantic_review_approve={used_review}`, `offline_replay_pass={replay_report.passed}` (`{replay_report.wall_time_sec}s`, `$0.00` API cost, SHA-256 matched=`{replay_report.patch_matched}`)",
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
    assert used_outline, "Expected agent to invoke patchcraft-outline!"
    assert used_review, "Expected agent to invoke patchcraft-review and get APPROVE!"
    assert replay_report.passed, f"Offline deterministic replay failed: {replay_report.format_text()}"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"


if __name__ == "__main__":
    main()
