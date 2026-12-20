"""Live DeepSeek Proof of Structured Multi-Language Failure Diagnostics Localization
(`FailureDiagnosticsParser` + `OutputExternalizer` auto-injection + `PatchSecurityScanner` + `PrReportGenerator`).

A blind-symptom failing pytest suite emits >18KB (220+ lines) of noisy runtime logs burying the real
bug inside `ledger/transfer.py::transfer_funds`. OutputExternalizer compacts the 18KB log and injects
workspace-filtered AST `[STRUCTURED FAILURE LOCATIONS]` so DeepSeek pinpoints the exact function
without burning turns grepping the full log.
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
from patchcraft.eval import HoldoutPatchVerifier, PrReportGenerator, TrajectoryAnalyzer


def _build_noisy_ledger_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "ledger").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "ledger" / "__init__.py").write_text("", encoding="utf-8")

    (repo_dir / "ledger" / "accounts.py").write_text(
        '''from __future__ import annotations


class AccountBook:
    def __init__(self, balances: dict[str, int]) -> None:
        self._balances = dict(balances)

    def balance(self, account_id: str) -> int:
        if account_id not in self._balances:
            raise KeyError(f"Unknown account: {account_id}")
        return self._balances[account_id]

    def adjust(self, account_id: str, delta: int) -> None:
        self._balances[account_id] = self.balance(account_id) + delta
''',
        encoding="utf-8",
    )

    (repo_dir / "ledger" / "transfer.py").write_text(
        '''from __future__ import annotations

from ledger.accounts import AccountBook


def transfer_funds(book: AccountBook, src: str, dst: str, amount: int) -> None:
    """Atomically move positive `amount` cents from `src` to `dst` without overdraft."""
    if amount <= 0:
        raise ValueError("Transfer amount must be positive")
    if src == dst:
        return
    # BUG: debits src without verifying sufficient balance, allowing negative overdraft!
    book.adjust(src, -amount)
    book.adjust(dst, amount)
''',
        encoding="utf-8",
    )

    (repo_dir / "ledger" / "noise.py").write_text(
        '''from __future__ import annotations


def emit_verbose_audit_trace(count: int = 220) -> None:
    for i in range(count):
        print(f"[AUDIT-TRACE seq={i:04d}] ledger.reconcile shard={i % 8} status=OK latency_ms=1.2 payload={'x' * 55}")
''',
        encoding="utf-8",
    )

    (repo_dir / "tests" / "test_transfer.py").write_text(
        '''import pytest
from ledger.accounts import AccountBook
from ledger.noise import emit_verbose_audit_trace
from ledger.transfer import transfer_funds


def test_transfer_rejects_overdraft_without_mutating_balances() -> None:
    emit_verbose_audit_trace(220)
    book = AccountBook({"alice": 500, "bob": 100})
    with pytest.raises(ValueError, match="Insufficient"):
        transfer_funds(book, "alice", "bob", 800)
    assert book.balance("alice") == 500
    assert book.balance("bob") == 100


def test_transfer_valid_movement_and_noop_self_transfer() -> None:
    book = AccountBook({"alice": 500, "bob": 100})
    transfer_funds(book, "alice", "bob", 200)
    assert book.balance("alice") == 300
    assert book.balance("bob") == 300
    transfer_funds(book, "alice", "alice", 50)
    assert book.balance("alice") == 300
''',
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial noisy ledger repo"], cwd=str(repo_dir), check=True, capture_output=True)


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
    with tempfile.TemporaryDirectory(prefix="pc_live_fail_loc_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo_dir = tmp / "ledger_repo"
        _build_noisy_ledger_repo(repo_dir)

        ckpt_store = LocalFileCheckpointStore(tmp / "ckpts")
        wt_mgr = GitWorktreeManager(repo_dir, worktree_base_dir=tmp / "wts")
        with wt_mgr.session("fail_loc_live", base_ref="HEAD") as wt:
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
                task_id="live_failure_localization",
                step_limit=10,
                cost_limit=0.25,
                enable_output_externalization=True,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                system_template=(
                    "You are PatchCraft inside the repo root working directory. Built-in single-line workspace commands:\n"
                    '- `patchcraft-edit <rel_path> {"old_str":"...","new_str":"..."}` (safe unique-match edit with rollback)\n'
                    "- `patchcraft-view <rel_path> <start_line> <end_line>`\n"
                    "Step 1: Run `pytest -s` directly (do NOT pipe to tail/head; OutputExternalizer will compact it and inject `[STRUCTURED FAILURE LOCATIONS]`).\n"
                    "Step 2: Inspect the implicated code, apply the minimal fix with `patchcraft-edit` (never edit tests), re-run `pytest -q`, "
                    "and finish immediately with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            res = agent.run(
                "A CI test in this repository is failing with verbose audit trace output. "
                "Reproduce it with `pytest -s`, fix the production bug without modifying any test files, "
                "verify all tests pass, and submit."
            )
            patch = wt_mgr.export_patch(wt.worktree_path)
            assert agent.latest_checkpoint_id is not None
            ckpt = ckpt_store.load("live_failure_localization", agent.latest_checkpoint_id)
            profile = TrajectoryAnalyzer().analyze_checkpoint(ckpt)
            cmds = [t.command_preview for t in profile.turns]
            injected_structured_locs = any(
                "STRUCTURED FAILURE LOCATIONS" in str(m.get("content", ""))
                for m in ckpt.messages
                if m.get("role") in ("user", "tool")
            )
            externalized_count = len(ckpt.externalized_outputs)

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wts")
        verification = verifier.verify(
            repo_dir,
            patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            disallow_test_edits=True,
            env=py_env,
            task_id="fail_loc_verify",
        )
        pr_report = PrReportGenerator().generate(
            patch,
            title="Fix Overdraft Validation in ledger/transfer.py",
            verification=verification,
            verify_command="pytest -q",
            trajectory=profile,
        )

    wall_time = round(time.perf_counter() - started, 3)
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_failure_localization"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "exit_status": res.get("exit_status"),
        "wall_time_sec": wall_time,
        "externalized_outputs": externalized_count,
        "injected_structured_failure_locations": injected_structured_locs,
        "security_scan_clean": pr_report.security_report.clean if pr_report.security_report else None,
        "trajectory_profile": profile.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "model_patch": patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "pr_summary.md").write_text(pr_report.render_markdown(), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Noisy-Log Failure Localization Proof",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            "- **Model**: `deepseek/deepseek-chat` + `OutputExternalizer` + `FailureDiagnosticsParser` (AST symbol binding) + `PatchSecurityScanner`",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{profile.total_steps}` | **Wall Time**: `{wall_time}s`",
            f"- **Externalized Giant Logs**: `{externalized_count}` | **Injected Structured AST Failure Locations**: `{injected_structured_locs}`",
            f"- **KV-Cache Hit Rate**: `{profile.overall_cache_hit_pct}%` | **Cache Breaks**: `{len(profile.cache_breaks)}`",
            f"- **Diff Security Scan**: `{'CLEAN (0 findings)' if payload['security_scan_clean'] else 'FINDINGS'}`",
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
    assert injected_structured_locs, "Expected OutputExternalizer to auto-inject STRUCTURED FAILURE LOCATIONS!"
    assert payload["security_scan_clean"] is True


if __name__ == "__main__":
    main()
