from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft import (
    ContextBudgetConfig,
    ContextBudgetMonitor,
    LocalFileCheckpointStore,
    LocalWorkspaceEnvironment,
    PatchCraftAgent,
)
from patchcraft.cli.main import app


def test_context_budget_monitor_tracks_deepseek_cache_advisories_and_cooldown() -> None:
    mon = ContextBudgetMonitor(
        ContextBudgetConfig(
            context_window_tokens=10_000,
            warn_step_ratio=0.80,
            warn_cost_ratio=0.80,
            warn_window_ratio=0.75,
            critical_ratio=0.92,
            advisory_cooldown_steps=2,
        )
    )

    # Normal usage: zero advisory emitted
    mon.record_turn({"prompt_tokens": 2000, "completion_tokens": 200, "prompt_cache_hit_tokens": 1600}, step=1, cost_usd=0.05)
    snap1 = mon.snapshot(
        step=1, step_limit=10, cost_usd=0.05, cost_limit=1.0,
        total_prompt_tokens=2000, total_cached_tokens=1600, total_completion_tokens=200,
    )
    assert snap1.pressure_level == "NORMAL"
    assert snap1.kv_cache_hit_pct == 80.0
    assert mon.maybe_render_advisory(snap1) == ""

    # Step 8/10 (80%) + 80% window fill -> WARNING advisory emitted
    mon.record_turn({"prompt_tokens": 8000, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 6400}}, step=8, cost_usd=0.40)
    snap8 = mon.snapshot(
        step=8, step_limit=10, cost_usd=0.40, cost_limit=1.0,
        total_prompt_tokens=10_000, total_cached_tokens=8000, total_completion_tokens=500,
    )
    assert snap8.pressure_level == "WARNING"
    adv8 = mon.maybe_render_advisory(snap8)
    assert "[BUDGET ADVISORY: WARNING]" in adv8
    assert "steps=8/10" in adv8

    # Immediate next step at WARNING is suppressed by cooldown (advisory_cooldown_steps=2),
    # UNLESS pressure escalates to CRITICAL!
    snap_same = snap8.model_copy(update={"step": 9, "steps_remaining": 1, "pressure_level": "WARNING"})
    assert mon.maybe_render_advisory(snap_same) == ""

    snap_crit = mon.snapshot(
        step=9, step_limit=10, cost_usd=0.95, cost_limit=1.0,
        total_prompt_tokens=19_500, total_cached_tokens=16_000, total_completion_tokens=800,
    )
    assert snap_crit.pressure_level == "CRITICAL"
    adv9 = mon.maybe_render_advisory(snap_crit)
    assert "[BUDGET ADVISORY: CRITICAL]" in adv9

    # State export & restore round-trip
    mon2 = ContextBudgetMonitor(mon.config)
    mon2.restore_state(mon.export_state())
    assert mon2.last_prompt_tokens == 8000
    assert len(mon2.turn_samples) == 2


def test_agent_appends_budget_advisory_to_tail_only_supports_status_and_cli_stats(tmp_path: Path) -> None:
    class _ScriptedModel:
        context_window = 128_000

        def __init__(self) -> None:
            self.calls = 0

        def serialize(self):
            return {}

        def query(self, messages):
            self.calls += 1
            if self.calls == 1:
                return {
                    "role": "assistant",
                    "content": "Checking status",
                    "extra": {
                        "cost": 0.85,
                        "actions": [{"command": "patchcraft-status"}],
                        "response": {
                            "usage": {
                                "prompt_tokens": 8000,
                                "completion_tokens": 100,
                                "prompt_cache_hit_tokens": 6800,
                            }
                        },
                    },
                }
            return {
                "role": "assistant",
                "content": "Done",
                "extra": {
                    "cost": 0.05,
                    "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nfixed"}],
                    "response": {
                        "usage": {
                            "prompt_tokens": 8500,
                            "completion_tokens": 80,
                            "prompt_cache_hit_tokens": 7650,
                        }
                    },
                },
            }

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    ckpt_store = LocalFileCheckpointStore(tmp_path / "ckpts")
    agent = PatchCraftAgent(
        model=_ScriptedModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        checkpoint_store=ckpt_store,
        workspace_root_for_editor=str(tmp_path),
        step_limit=5,
        cost_limit=1.0,
        system_template="STATIC_SYSTEM_PREFIX",
        instance_template="TASK: {{task}}",
        enable_budget_advisory=True,
    )
    res = agent.run("verify budget advisory")
    assert res["exit_status"] == "Submitted"

    # Invariant: System & Task prefix remain 100% untouched (zero KV-Cache break!)
    assert agent.messages[0]["content"] == "STATIC_SYSTEM_PREFIX"
    assert agent.messages[1]["content"] == "TASK: verify budget advisory"

    # Observation tail contains BOTH patchcraft-status report AND proactive BUDGET ADVISORY (cost=85% >= 80%)
    obs_text = agent.messages[3]["content"]
    assert "[PATCHCRAFT BUDGET STATUS:" in obs_text
    assert "[BUDGET ADVISORY: WARNING]" in obs_text
    assert agent.metrics.cached_tokens == 6800 + 7650

    # CLI `patchcraft stats <checkpoint.json> --json` reports accurate KV-Cache & savings stats
    ckpt_files = sorted((tmp_path / "ckpts").rglob("*.json"))
    assert ckpt_files
    cli_res = CliRunner().invoke(app, ["stats", str(ckpt_files[-1]), "--json"])
    assert cli_res.exit_code == 0, cli_res.output
    data = json.loads(cli_res.output)
    assert data["prompt_tokens"] == 16500
    assert data["cached_tokens"] == 14450
    assert data["kv_cache_hit_pct"] > 85.0
    assert data["estimated_cache_savings_usd"] > 0.0
    assert data["last_prompt_tokens"] == 8500
