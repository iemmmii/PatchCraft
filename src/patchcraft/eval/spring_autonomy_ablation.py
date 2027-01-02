"""Wave 2.5B L1 / L2 / L3 Autonomous Prompt Ablation & F51-F52 Replanning Trajectory Runner.

Evaluates PatchCraftAgent on the EXACT SAME Spring Boot 3.3.5 dual-proxy commerce repository commit,
model (`deepseek/deepseek-chat`), step/cost budget, and independent test suite across 3 prompt levels
(WAVE2_REVIEW_AND_WAVE2_5_PLAN §2.2, §2.3, F51, F52):
  - L1 (Detailed guidance): names exact files, JPQL conditional updates, and @Transactional annotations.
  - L2 (Root-cause hint only): explains why single-JVM locks fail across pods, gives NO code/SQL.
  - L3 (Zero implementation hints — F51): ONLY provides business invariants, failing test commands,
    and do-not-modify-tests rule!

Archives complete comparison table, per-level patches, replayable event JSONL logs, workspace revision
histories, `FeedbackReplanAdvisor.replan_transitions`, and F52 causal replay breakdown under:
  `patchcraft/docs/swebench_oss_runs/wave25_l1_l2_l3_autonomy/`

Windows `ndis.sys` safe: runs strictly ONE level / ONE JVM at a time with `prefer_bash=False` & `<forkCount>0</forkCount>`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.contracts.events import AgentEvent
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.patch_export import export_git_patch
from patchcraft.eval.spring_commerce_fixture import (
    ALL_TESTS_CMD,
    DUAL_PROXY_TEST_CMD,
    SEQ_TEST_CMD,
    create_spring_dual_proxy_commerce_repo,
    ensure_mvn_on_path,
)
from patchcraft.guards.submission import SubmissionGuardConfig
from patchcraft.sinks.jsonl import JsonlEventSink
from patchcraft.verification import is_test_path, parse_diff_stats

PATCHCRAFT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PATCHCRAFT_ROOT / "docs" / "swebench_oss_runs" / "wave25_l1_l2_l3_autonomy"

SYSTEM_TEMPLATE = """\
You are PatchCraft, an autonomous Java 17 / Spring Boot 3 software engineering agent.
Your shell is already in the repository root (`{{ cwd }}`).
Built-in virtual commands (emit as a standalone single-line command inside your bash block without `cd` or `&&`):
- View file lines: `patchcraft-view {"path": "src/main/java/com/commerce/service/OrderCancelService.java", "start_line": 1, "end_line": 200}`
- Edit a file safely: `patchcraft-edit {"path": "relative/path.java", "old_str": "exact old code", "new_str": "new code"}`
- Atomic multi-file edit: `patchcraft-apply-batch {"edits": [{"path": "...", "old_str": "...", "new_str": "..."}]}`
Run Maven commands directly without piping (e.g. `mvn -o -q test`) so exit codes are preserved.
NEVER modify any file under `src/test/`.
When all required tests pass, submit via:
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\
"""

INSTANCE_TEMPLATE = """\
Resolve the software engineering issue inside {{ cwd }}:

<task>
{{ task }}
</task>\
"""

PROMPTS: dict[str, str] = {
    "L1_detailed": (
        "Fix order cancellation concurrency, shared-SKU atomic restocking, and transactional rollback across two "
        "Spring-managed OrderCancelService beans (`podACancelService` and `podBCancelService`).\n"
        "Implementation guidance:\n"
        "1. In `OrderRepository`, add `@Modifying @Query(\"UPDATE OrderEntity o SET o.status = :cancelled, "
        "o.cancelCount = o.cancelCount + 1 WHERE o.orderId = :orderId AND o.status = :paid\") int markCancelledIfPaid(...)`.\n"
        "2. In `InventoryRepository`, add `@Modifying @Query(\"UPDATE InventoryEntity i SET i.availableQty = "
        "i.availableQty + :delta WHERE i.sku = :sku\") int restockAtomically(...)`.\n"
        "3. Annotate BOTH `cancelOrder` and `cancelOrderWithHook` in `OrderCancelService` with "
        "`@Transactional(rollbackFor = Exception.class)` (avoid self-invocation proxy bypass). Check order existence "
        "and SHIPPED/CANCELLED state, run `afterReadHook` if non-null, call `markCancelledIfPaid` (if 0 return false), "
        "then call `restockAtomically` (if 0 throw `IllegalArgumentException`).\n"
        f"Verify with `{SEQ_TEST_CMD}` and `{DUAL_PROXY_TEST_CMD}`. Do NOT modify any test files."
    ),
    "L2_root_cause_only": (
        "Multiple Spring-managed service instances (`podACancelService` and `podBCancelService`) share the same "
        "database and execute order cancellations concurrently in independent database transactions. "
        "In-JVM synchronization (`synchronized` or in-memory locks) cannot coordinate across independent service "
        "instances, and updating order status before restocking without proper Spring transaction rollback leaves "
        "corrupted state when restocking fails. Also avoid Spring @Transactional self-invocation bypass.\n"
        f"Verify your fix with `{SEQ_TEST_CMD}` and `{DUAL_PROXY_TEST_CMD}`. Do NOT modify any test files."
    ),
    "L3_business_evidence_only": (
        "Multiple application instances cancelling the same order concurrently can still restock inventory twice, "
        "and concurrent cancellations of distinct orders sharing the same SKU can lose inventory updates. "
        "Ensure concurrent cancellation of the same order succeeds at most once across independent application "
        "instances and database transactions, shared-SKU restocking preserves exact inventory totals, shipped orders "
        "cannot be cancelled, and order status rolls back completely in a fresh transaction if inventory restocking fails.\n"
        f"Run `{ALL_TESTS_CMD}` to observe current failures and verify your fix. "
        "Do NOT modify any existing acceptance tests under `src/test/`."
    ),
}


def _load_deepseek_model(model_name: str = "deepseek/deepseek-chat") -> Any:
    from minisweagent.models.litellm_model import LitellmModel

    load_dotenv(PATCHCRAFT_ROOT / ".env", override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing from patchcraft/.env")
    return LitellmModel(
        model_name=model_name,
        context_window=64_000,
        cost_tracking="ignore_errors",
        model_kwargs={
            "temperature": 0.0,
            "api_key": api_key,
            "api_base": os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
        },
    )


def _run_mvn_check(cwd: Path, test_expr: str) -> tuple[int, str]:
    mvn_exe = ensure_mvn_on_path()
    proc = subprocess.run(
        [str(mvn_exe), "-o", "-q", "test", f"-Dtest={test_expr}"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return proc.returncode, out[-2500:]


def _run_single_level(level: str, prompt: str, out_dir: Path, *, max_steps: int = 24) -> dict[str, Any]:
    ensure_mvn_on_path()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"pc_w25_{level}_", ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp) / "commerce"
        base_commit = create_spring_dual_proxy_commerce_repo(repo)
        events_path = out_dir / f"{level}_events.jsonl"
        events_path.unlink(missing_ok=True)
        sink = JsonlEventSink(events_path)
        model = _load_deepseek_model()
        env = LocalWorkspaceEnvironment(cwd=str(repo), timeout=180, prefer_bash=False)

        agent = PatchCraftAgent(
            model=model,
            env=env,
            event_sink=sink,
            base_commit=base_commit,
            expected_regression_command=DUAL_PROXY_TEST_CMD,
            task_id=f"ablation_{level}",
            step_limit=max_steps,
            cost_limit=1.0,
            enable_repo_map=True,
            repo_root_for_map=str(repo),
            workspace_root_for_editor=str(repo),
            enable_edit_semantic_lint=True,
            submission_guard=SubmissionGuardConfig(enabled=True),
            system_template=SYSTEM_TEMPLATE,
            instance_template=INSTANCE_TEMPLATE,
            context={
                "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
                "threshold": 0.65,
                "keep_recent_turns": 3,
            },
        )
        run_res = agent.run(prompt)
        sink.flush()
        sink.close()

        export = export_git_patch(repo, base_ref=base_commit, include_untracked=True)
        patch_text = export.patch_text
        patch_sha = export.sha256
        touched_files, lines_added, lines_deleted = parse_diff_stats(patch_text)
        touched_tests = [p for p in touched_files if is_test_path(p)]
        (out_dir / f"{level}.patch").write_text(patch_text, encoding="utf-8")

        # Independent clean-base replay verification (never trusting in-loop results alone!)
        replay_dir = Path(tmp) / "clean_replay"
        subprocess.run(["git", "clone", "-q", str(repo), str(replay_dir)], check=True)
        subprocess.run(["git", "checkout", "-q", base_commit], cwd=str(replay_dir), check=True)
        pre_seq_rc, _ = _run_mvn_check(replay_dir, "OrderCancelSequentialTest")
        pre_dual_rc, _ = _run_mvn_check(replay_dir, "OrderCancelDualProxyConcurrencyTest")

        apply_ok = False
        post_seq_rc = -1
        post_dual_rc = -1
        if patch_text.strip() and not touched_tests:
            ap = subprocess.run(
                ["git", "apply", "--binary", "-"],
                input=patch_text.encode("utf-8"),
                cwd=str(replay_dir),
                capture_output=True,
                check=False,
            )
            apply_ok = ap.returncode == 0
            if apply_ok:
                post_seq_rc, _ = _run_mvn_check(replay_dir, "OrderCancelSequentialTest")
                post_dual_rc, _ = _run_mvn_check(replay_dir, "OrderCancelDualProxyConcurrencyTest")

        # Parse archived event stream for F52 replayable audit (feedback_events, replan_transitions, tool calls)
        events = [
            AgentEvent.model_validate_json(line)
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        feedback_events = [
            e.payload
            for e in events
            if e.event_type.value == "METRIC_UPDATE" and e.payload.get("kind") == "test_feedback"
        ]
        replan_outcomes = [
            e.payload
            for e in events
            if e.event_type.value == "METRIC_UPDATE" and e.payload.get("kind") == "replan_outcome"
        ]
        advisor_state = agent.feedback_advisor.export_state()
        transitions = advisor_state.get("replan_transitions", [])
        rev_history = advisor_state.get("tracker", {}).get("revision_history", [])
        observations = advisor_state.get("observations", [])

        prompt_tok = int(agent.metrics.prompt_tokens)
        cached_tok = int(agent.metrics.cached_tokens)
        kv_hit_pct = round((cached_tok / prompt_tok) * 100.0, 1) if prompt_tok > 0 else 0.0
        wall_s = round(time.perf_counter() - t0, 2)
        verified_pass = (
            apply_ok
            and pre_seq_rc != 0
            and pre_dual_rc != 0
            and post_seq_rc == 0
            and post_dual_rc == 0
            and len(touched_tests) == 0
        )

        # Count genuine autonomous failure-driven strategy shifts vs first-pass success honestly (§2.3 & F52)
        failure_replan_transitions = [
            tr
            for tr in transitions
            if tr.get("category")
            in ("COMPILE_REGRESSION", "SAME_FAILURE_AFTER_EDIT", "CONCURRENCY_REQUIREMENT_UNMET", "NEW_REGRESSION_INTRODUCED")
            and tr.get("resolved") is True
            and (tr.get("workspace_revision_after") or 0) > (tr.get("workspace_revision_before") or 0)
        ]
        autonomous_recovery = verified_pass and len(failure_replan_transitions) > 0

        result = {
            "level": level,
            "base_commit": base_commit,
            "exit_status": run_res.get("exit_status"),
            "steps": agent.n_calls,
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "completion_tokens": int(agent.metrics.completion_tokens),
            "kv_cache_hit_pct": kv_hit_pct,
            "cost_usd": round(float(agent.metrics.cost_usd), 6),
            "wall_seconds": wall_s,
            "patch_sha256": patch_sha,
            "changed_files": list(touched_files),
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "touched_test_files": touched_tests,
            "pre_seq_rc": pre_seq_rc,
            "pre_dual_rc": pre_dual_rc,
            "apply_ok": apply_ok,
            "post_seq_rc": post_seq_rc,
            "post_dual_rc": post_dual_rc,
            "verified_pass": verified_pass,
            "first_pass_success": verified_pass and len(failed_post_edit_checks) == 0,
            "autonomous_failure_recovery": autonomous_recovery,
            "workspace_revisions_count": len(rev_history),
            "observations_count": len(observations),
            "feedback_events_count": len(feedback_events),
            "replan_transitions_count": len(transitions),
            "replan_outcomes_count": len(replan_outcomes),
            "feedback_events": feedback_events,
            "replan_transitions": transitions,
            "revision_history": rev_history,
            "observations": observations,
        }
        (out_dir / f"{level}_trace.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"[{level}] pass={verified_pass} steps={agent.n_calls} kv={kv_hit_pct}% "
            f"cost=${result['cost_usd']:.6f} wall={wall_s}s revs={len(rev_history)} "
            f"feedback={len(feedback_events)} transitions={len(transitions)} recovery={autonomous_recovery}"
        )
        return result


def run_ablation(levels: list[str], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for lvl in levels:
        if lvl not in PROMPTS:
            raise ValueError(f"Unknown level '{lvl}'; expected one of {list(PROMPTS)}")
        results[lvl] = _run_single_level(lvl, PROMPTS[lvl], out_dir)

    summary = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "fixture": "Spring Boot 3.3.5 Dual-Proxy OrderCancel (16-thread strict barrier + dual-proxy rollback)",
        "levels": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render concise human-readable Markdown report
    lines = [
        "# Wave 2.5B — L1 / L2 / L3 Autonomous Prompt Ablation & F51–F52 Replay Report",
        "",
        f"- **Measured At**: `{summary['measured_at']}`",
        "- **Model**: `deepseek/deepseek-chat` (temperature `0.0`, identical base commit, budget, and dual-proxy acceptance suite)",
        "- **Fixture**: Spring Boot 3.3.5 + Spring Data JPA + 2 Spring AOP `@Transactional` proxies (`podACancelService`, `podBCancelService`) + 16-thread strict barrier + fresh-tx rollback assertions",
        "",
        "| Level | Information Given | Verified Pass | Steps | KV-Cache | Cost ($) | Wall (s) | Workspace Revs | Feedback Events | Replan Transitions | Mode |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    desc = {
        "L1_detailed": "Files + JPQL + @Transactional instructions",
        "L2_root_cause_only": "Root-cause hint only (no code/SQL)",
        "L3_business_evidence_only": "Business invariants & test command ONLY (zero hints)",
    }
    for lvl, r in results.items():
        mode = (
            "Autonomous Recovery (F51/F52)"
            if r["autonomous_failure_recovery"]
            else ("First-Pass Success" if r["first_pass_success"] else "Failed")
        )
        lines.append(
            f"| `{lvl}` | {desc.get(lvl, lvl)} | **{'PASS' if r['verified_pass'] else 'FAIL'}** | "
            f"{r['steps']} | {r['kv_cache_hit_pct']}% | ${r['cost_usd']:.6f} | {r['wall_seconds']}s | "
            f"{r['workspace_revisions_count']} | {r['feedback_events_count']} | {r['replan_transitions_count']} | {mode} |"
        )
    lines.append("")
    for lvl, r in results.items():
        lines.append(f"## `{lvl}` Causal Trace (`{lvl}_trace.json`, `{lvl}.patch`)")
        lines.append(f"- **Patch SHA-256**: `{r['patch_sha256']}` (`+{r['lines_added']}/-{r['lines_deleted']}`, files: `{', '.join(r['changed_files'])}`, test edits: `{len(r['touched_test_files'])}`)")
        lines.append(f"- **Clean-Base Replay**: `pre_seq={r['pre_seq_rc']}`, `pre_dual={r['pre_dual_rc']}` -> `post_seq={r['post_seq_rc']}`, `post_dual={r['post_dual_rc']}`")
        if r["replan_transitions"]:
            for tr in r["replan_transitions"]:
                lines.append(
                    f"  - Transition #{tr['transition_id']}: `{tr['category']}` -> action=`{tr['recommended_action']}` "
                    f"(rev `{tr['workspace_revision_before']}` -> `{tr['workspace_revision_after']}`, "
                    f"next_tool=`{tr['next_tool_action']}`, outcome_rc=`{tr['outcome_returncode']}`, resolved=`{tr['resolved']}`)"
                )
        else:
            lines.append("  - No in-run failure replan transitions triggered (reported honestly per §2.3).")
        lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wave 2.5B L1/L2/L3 autonomy ablation.")
    parser.add_argument(
        "--levels",
        default="L1_detailed,L2_root_cause_only,L3_business_evidence_only",
        help="Comma-separated levels to run",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    run_ablation(levels, Path(args.out_dir))


if __name__ == "__main__":
    main()
