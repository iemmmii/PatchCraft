from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft.agents import CostAwareModelRouter, ModelRouterConfig, PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.environments import LocalWorkspaceEnvironment
from patchcraft.eval import EvalGateThresholds, EvalLeaderboardAggregator


def test_cost_aware_model_router_adaptive_turn_escalates_on_errors_and_routes_side_calls(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def inc(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

    # Fast tier handles turn 1 (initial discovery) + turn 2 (clean read-only navigation) + side compaction calls
    fast_model = DeterministicModel(
        outputs=[
            make_output("Step 1 fast inspect", [{"command": "patchcraft-find-symbol inc"}], cost=0.01),
            make_output("Step 2 fast test fail", [{"command": "exit 1"}], cost=0.01),
        ],
        query_text_output="Compacted summary from fast tier",
        cost_per_call=0.01,
    )
    # Primary tier handles step 3 (escalated because step 2 failed with returncode=1!)
    primary_model = DeterministicModel(
        outputs=[
            make_output(
                "Step 3 primary fix and submit",
                [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nFixed via primary tier"}],
                cost=0.10,
            ),
        ],
        cost_per_call=0.10,
    )

    agent = PatchCraftAgent(
        model=primary_model,
        fast_model=fast_model,
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        model_router=ModelRouterConfig(mode="adaptive_turn", sticky_primary_after_escalation=True),
        enable_repo_map=False,
        system_template="You are PatchCraft.",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Fix calc.py")
    assert res["exit_status"] == "Submitted"
    assert agent.model_router is not None
    tiers = [d.tier for d in agent.model_router.decisions]
    assert tiers == ["fast", "fast", "primary"]
    assert agent.model_router.decisions[2].reason == "error_or_guard_escalation"

    # Side call query_text routes strictly to fast_model
    summary = agent.model_router.query_text("Summarize history")
    assert "fast tier" in summary
    stats = agent.model_router.stats()
    assert stats["fast_turns"] == 2
    assert stats["primary_turns"] == 1
    assert stats["side_fast_calls"] == 1
    assert stats["total_cost_usd"] > 0.0

    # Review #19 regression: OpenAI/LiteLLM `role="tool"` failure observations MUST trigger error_or_guard_escalation!
    router = CostAwareModelRouter(
        primary_model=DeterministicModel(outputs=[make_output("Primary", [{"command": "ls"}], cost=0.05)]),
        fast_model=DeterministicModel(outputs=[make_output("Fast", [{"command": "ls"}], cost=0.01)]),
        config=ModelRouterConfig(mode="adaptive_turn"),
    )
    tool_fail_history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
        {"role": "assistant", "content": "run tests", "extra": {"actions": [{"command": "pytest -q"}]}},
        {"role": "tool", "content": "<returncode>1</returncode>\n<output>1 failed in 0.02s\nAssertionError</output>"},
    ]
    resp = router.query(tool_fail_history)
    assert resp["extra"]["routed_tier"] == "primary"
    assert resp["extra"]["routing_reason"] == "error_or_guard_escalation"


def test_task_phase_router_pins_main_loop_for_kv_cache_and_uses_fast_model_for_subagent(tmp_path: Path) -> None:
    fast_model = DeterministicModel(
        outputs=[
            make_output("Subagent inspect", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nFound bug"}], cost=0.005),
        ],
        cost_per_call=0.005,
    )
    primary_model = DeterministicModel(
        outputs=[
            make_output("Delegate exploration", [{"command": 'patchcraft-explore "Locate bug"'}], cost=0.05),
            make_output("Submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDone"}], cost=0.05),
        ],
        cost_per_call=0.05,
    )

    agent = PatchCraftAgent(
        model=primary_model,
        fast_model=fast_model,
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        enable_repo_map=False,
        system_template="You are PatchCraft.",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Investigate and fix")
    assert res["exit_status"] == "Submitted"
    assert agent.model_router is not None
    # Main loop pinned 100% to primary_model for zero KV-Cache breaks; subagent ran on fast_model!
    assert [d.tier for d in agent.model_router.decisions] == ["primary", "primary"]
    assert fast_model.current_index == 0  # 1 scripted call consumed by subagent on fast_model!


def test_eval_leaderboard_aggregator_real_docs_and_ci_regression_gate(tmp_path: Path) -> None:
    # 1. Verify against real archived DeepSeek benchmark runs in docs/eval_runs
    real_eval_dir = Path(__file__).resolve().parents[2] / "docs" / "eval_runs"
    if real_eval_dir.is_dir():
        report = EvalLeaderboardAggregator(
            EvalGateThresholds(min_resolve_rate_pct=90.0, min_avg_cache_hit_pct=70.0)
        ).aggregate(real_eval_dir)
        assert report.total_benchmarks >= 8
        assert report.overall_resolve_rate_pct >= 90.0
        assert report.total_disallowed_test_edits == 0
        assert report.gate_passed is True
        md = report.render_markdown()
        assert "PatchCraft Evaluation Leaderboard & CI Quality Gate" in md
        assert "deepseek_native_tools" in md

    # 2. Verify CI regression gate catches tampered test edit + leaked secret in synthetic run
    bad_dir = tmp_path / "run_regression"
    bad_dir.mkdir()
    (bad_dir / "results.json").write_text(
        json.dumps(
            {
                "model": "test-model",
                "wall_time_sec": 3.2,
                "cache_hit_pct": 25.0,
                "verification": {
                    "resolved": False,
                    "disallowed_test_edits": ["tests/test_app.py"],
                    "total_churn": 4,
                },
                "model_patch": 'diff --git a/app.py b/app.py\n+API_KEY = "sk-LEAKED012345678901234567890"\n',
            }
        ),
        encoding="utf-8",
    )
    cli_res = CliRunner().invoke(
        app,
        ["eval-report", str(tmp_path), "--min-resolve-rate", "80", "--min-cache-hit", "60", "--enforce-gate"],
    )
    assert cli_res.exit_code == 1
    assert "CI Gate Violations" in cli_res.stdout
    assert "Disallowed test edits" in cli_res.stdout
    assert "Security scan failed" in cli_res.stdout
