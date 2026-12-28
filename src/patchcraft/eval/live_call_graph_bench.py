"""Live DeepSeek End-to-End Proof: Tree-sitter `call_graph` Multi-Hop Impact Repair + `$0` Replay.

Constructs a 4-file Python pricing/refund repo (`billing/rates.py`, `billing/cart.py`, `billing/refund.py`,
`billing/api.py`) where a shared helper `apply_tax(cents, region)` returns raw cents instead of rounding
and needs a regional rate fix across its 2-hop callers without regressing tax-exempt refunds.
Agent inspects multi-hop upstream callers via `patchcraft-call-graph`, applies minimal coordinated fix,
runs `patchcraft-review`, and verifies via `HoldoutPatchVerifier`, `PatchSecurityScanner`, `$0`
`TrajectoryReplayVerifier`, and `TrajectoryRegressionGate`.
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
from patchcraft.eval import (
    HoldoutPatchVerifier,
    RegressionGatePolicy,
    TrajectoryAnalyzer,
    TrajectoryRegressionGate,
    TrajectoryReplayVerifier,
)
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

    # Bug 1: compute_tax truncates with int() instead of half-up rounding, and ignores 'EU' rate (20%)
    (repo_dir / "billing" / "rates.py").write_text(
        "from __future__ import annotations\n\n"
        "TAX_RATES_BPS = {'US': 800, 'UK': 2000}\n\n"
        "def compute_tax_cents(subtotal_cents: int, region: str) -> int:\n"
        "    bps = TAX_RATES_BPS.get(region, 0)\n"
        "    return int(subtotal_cents * bps / 10000)\n",
        encoding="utf-8",
    )
    # Caller 1 (hop 1): cart checkout
    (repo_dir / "billing" / "cart.py").write_text(
        "from __future__ import annotations\n\n"
        "from billing.rates import compute_tax_cents\n\n"
        "def price_cart(subtotal_cents: int, region: str) -> dict[str, int]:\n"
        "    tax = compute_tax_cents(subtotal_cents, region)\n"
        "    return {'subtotal': subtotal_cents, 'tax': tax, 'total': subtotal_cents + tax}\n",
        encoding="utf-8",
    )
    # Caller 2 (hop 1): refund calculator (Bug 2: forgot to pass region to compute_tax_cents when tax_included=True)
    (repo_dir / "billing" / "refund.py").write_text(
        "from __future__ import annotations\n\n"
        "from billing.rates import compute_tax_cents\n\n"
        "def calculate_refund_cents(subtotal_cents: int, region: str, *, include_tax: bool = True) -> int:\n"
        "    if not include_tax:\n"
        "        return subtotal_cents\n"
        "    tax = compute_tax_cents(subtotal_cents, 'US')\n"
        "    return subtotal_cents + tax\n",
        encoding="utf-8",
    )
    # Caller 3 (hop 2): API facade calling price_cart & calculate_refund_cents
    (repo_dir / "billing" / "api.py").write_text(
        "from __future__ import annotations\n\n"
        "from billing.cart import price_cart\n"
        "from billing.refund import calculate_refund_cents\n\n"
        "def checkout_summary(subtotal_cents: int, region: str) -> dict[str, int]:\n"
        "    priced = price_cart(subtotal_cents, region)\n"
        "    priced['full_refund'] = calculate_refund_cents(subtotal_cents, region, include_tax=True)\n"
        "    return priced\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_billing.py").write_text(
        "from billing.api import checkout_summary\n"
        "from billing.rates import compute_tax_cents\n"
        "from billing.refund import calculate_refund_cents\n\n"
        "def test_eu_tax_rate_and_half_up_rounding():\n"
        "    assert compute_tax_cents(999, 'US') == 80\n"
        "    assert compute_tax_cents(1000, 'EU') == 200\n\n"
        "def test_refund_matches_checkout_region_tax():\n"
        "    summary = checkout_summary(1000, 'EU')\n"
        "    assert summary == {'subtotal': 1000, 'tax': 200, 'total': 1200, 'full_refund': 1200}\n"
        "    assert calculate_refund_cents(1000, 'EU', include_tax=False) == 1000\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init billing repo"], cwd=str(repo_dir), check=True, capture_output=True)

    holdout_file = repo_dir / "tests" / "test_billing_holdout.py"
    holdout_file.write_text(
        "from billing.api import checkout_summary\n"
        "from billing.rates import compute_tax_cents\n"
        "from billing.refund import calculate_refund_cents\n\n"
        "def test_holdout_half_up_boundary_and_uk_refund():\n"
        "    # 125 * 800 / 10000 = 10.0; 131 * 800 / 10000 = 10.48 -> 10; 132 * 800 / 10000 = 10.56 -> 11\n"
        "    assert compute_tax_cents(131, 'US') == 10\n"
        "    assert compute_tax_cents(132, 'US') == 11\n"
        "    # Exact half boundary: 125 * 2000 / 10000 = 25; 105 * 2000 / 10000 = 21; 103 * 2000 / 10000 = 20.6 -> 21\n"
        "    assert compute_tax_cents(103, 'EU') == 21\n"
        "    assert calculate_refund_cents(1000, 'UK', include_tax=True) == 1200\n"
        "    assert checkout_summary(500, 'UK')['full_refund'] == 600\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_billing_holdout.py"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_billing_holdout.py"],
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
    with tempfile.TemporaryDirectory(prefix="pc_live_call_graph_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo = tmp / "billing_repo"
        holdout_patch = build_billing_repo(repo)
        wt_mgr = GitWorktreeManager(repo, worktree_base_dir=tmp / "wt")
        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")

        with wt_mgr.session("call_graph_live", base_ref="HEAD") as wt:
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
                task_id="live_call_graph",
                step_limit=12,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True, check_python_syntax=True),
                system_template=(
                    "You are PatchCraft. Run each built-in virtual command as a standalone single-line command (no `&&` or `;`):\n"
                    '- `patchcraft-call-graph {"symbol": "...", "direction": "callers", "depth": 2}`\n'
                    "- `patchcraft-read-symbol <symbol>`\n"
                    '- `patchcraft-apply-batch {"edits": [{"path": "...", "old_str": "...", "new_str": "..."}]}`\n'
                    "- `patchcraft-review`\n"
                    "- `pytest -q`\n"
                    "Finish immediately with standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` once tests pass."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            task_prompt = (
                "Tests fail for regional tax rounding (`EU` = 2000 bps, half-up rounding `(subtotal * bps + 5000) // 10000`) "
                "and regional refunds. Do NOT edit test files:\n"
                "1. Use `patchcraft-call-graph` on `compute_tax_cents` (`direction: \"callers\"`, `depth: 2`) to discover all upstream callers.\n"
                "2. Inspect impacted production functions, fix both `billing/rates.py` and any buggy caller atomically with `patchcraft-apply-batch`.\n"
                "3. Run `pytest -q` and `patchcraft-review`, then submit."
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)
            latest_ckpt = ckpt_store.load_latest("live_call_graph")
            assert latest_ckpt is not None
            ckpt_file = tmp / "final_ckpt.json"
            ckpt_file.write_text(latest_ckpt.model_dump_json(indent=2), encoding="utf-8")
            profile = TrajectoryAnalyzer().analyze_file(ckpt_file)

            all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
            used_call_graph = "[AST CALL GRAPH: compute_tax_cents]" in all_obs
            saw_2hop_api = "checkout_summary" in all_obs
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
            task_id="call_graph_holdout",
        )
        replay_report = TrajectoryReplayVerifier().replay_checkpoint(
            ckpt_file,
            repo,
            expected_patch=model_patch,
            env=py_env,
        )
        sec_report = PatchSecurityScanner().scan_diff(model_patch)

        wall_time = round(time.perf_counter() - started, 3)
        out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_call_graph"
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": "deepseek/deepseek-chat",
            "mode": "treesitter_call_graph_impact_repair",
            "exit_status": result.get("exit_status"),
            "wall_time_sec": wall_time,
            "used_call_graph": used_call_graph,
            "saw_2hop_caller": saw_2hop_api,
            "used_review_approve": used_review,
            "deterministic_replay": replay_report.model_dump(mode="json", exclude={"replayed_diff"}),
            "security_scan_clean": sec_report.clean,
            "trajectory_profile": profile.model_dump(mode="json"),
            "verification": verification.model_dump(mode="json"),
            "model_patch": model_patch,
        }
        res_file = out_dir / "results.json"
        res_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Verify TrajectoryRegressionGate: candidate checkpoint vs archived results.json (exact 0-drift parity)
        reg_gate = TrajectoryRegressionGate(
            RegressionGatePolicy(max_step_delta=0, max_cost_delta_pct=0.0, max_kv_cache_drop_pp=0.0)
        ).evaluate(ckpt_file, res_file, baseline_label="checkpoint", candidate_label="results_json")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Benchmark: Tree-sitter AST `call_graph` Multi-Hop Impact Repair + `$0` Replay",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Capabilities Verified**: `call_graph_used={used_call_graph}`, `two_hop_caller_traced={saw_2hop_api}`, `review_approve={used_review}`, `offline_replay_pass={replay_report.passed}` (`{replay_report.wall_time_sec}s`, `$0.00`, SHA-256 matched=`{replay_report.patch_matched}`), `regression_gate_pass={reg_gate.passed}`",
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
    assert used_call_graph and saw_2hop_api, "Expected agent to inspect 2-hop callers via patchcraft-call-graph!"
    assert replay_report.passed, f"Offline replay failed: {replay_report.format_text()}"
    assert verification.resolved, f"Holdout verification failed: {verification.error}\n{verification.test_output}"
    assert sec_report.clean, f"Security scan failed: {sec_report.findings}"
    assert reg_gate.passed, f"Regression gate failed: {reg_gate.render_markdown()}"


if __name__ == "__main__":
    main()
