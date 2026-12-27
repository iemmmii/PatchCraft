from __future__ import annotations

import json
import subprocess
from pathlib import Path

from patchcraft import LocalFileCheckpointStore, LocalWorkspaceEnvironment, PatchCraftAgent
from patchcraft.agents.plan_manager import PatchPlanManager


def test_patch_plan_manager_lifecycle_scope_drift_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)
    (tmp_path / "cache.py").write_text("LIMIT = 10\n", encoding="utf-8")
    (tmp_path / "unrelated.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    # 1. Pure PatchPlanManager unit checks
    mgr = PatchPlanManager()
    mgr.set_plan(
        hypothesis="LRU cache does not refresh key order on get()",
        target_files=["cache.py"],
        verification_command="pytest -q",
        steps=[
            {"step_id": "s1", "kind": "EDIT", "title": "Move accessed key to end in get()"},
            {"step_id": "s2", "kind": "VERIFY", "title": "Run pytest -q"},
        ],
    )
    mgr.update_step("s1", "DONE", evidence="Updated cache.py")
    assert mgr.check_drift(["cache.py"])["has_drift"] is False
    drift = mgr.check_drift(["cache.py", "unrelated.py"])
    assert drift["has_drift"] is True
    assert drift["unplanned_files"] == ["unrelated.py"]

    # 2. Agent native `manage_plan` dispatch + Checkpoint save/resume persistence
    class _DummyModel:
        context_window = 128_000

        def query(self, messages):  # pragma: no cover
            raise NotImplementedError

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

        def serialize(self):
            return {}

    ckpts = LocalFileCheckpointStore(tmp_path / "ckpts")
    agent1 = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        checkpoint_store=ckpts,
        workspace_root_for_editor=str(tmp_path),
        task_id="plan_ckpt_task",
        step_limit=5,
        system_template="STATIC_SYS",
        instance_template="{{task}}",
    )
    out_set = agent1.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "tool_name": "manage_plan",
                        "arguments": json.dumps(
                            {
                                "action": "set",
                                "hypothesis": "Off-by-one eviction",
                                "target_files": ["cache.py"],
                                "verification_command": "pytest -q",
                                "steps": [{"step_id": "s1", "kind": "EDIT", "title": "Fix LIMIT"}],
                            }
                        ),
                    },
                    {
                        "tool_name": "manage_plan",
                        "arguments": json.dumps({"action": "update_step", "step_id": "s1", "status": "DONE", "evidence": "edited"}),
                    },
                ]
            }
        }
    )
    assert out_set[0]["returncode"] == 0 and "[EXECUTION PLAN]" in out_set[0]["output"]
    assert out_set[1]["returncode"] == 0 and "(1/1 steps DONE)" in out_set[1]["output"]

    # Modify planned file + unplanned file -> `patchcraft-plan check` detects scope drift!
    (tmp_path / "cache.py").write_text("LIMIT = 20\n", encoding="utf-8")
    (tmp_path / "unrelated.py").write_text("X = 2\n", encoding="utf-8")
    out_check = agent1.execute_actions(
        {"extra": {"actions": [{"tool_name": "manage_plan", "arguments": json.dumps({"action": "check"})}]}}
    )
    assert out_check[0]["returncode"] == 0
    assert "SCOPE DRIFT WARNING" in out_check[0]["output"]
    assert "unrelated.py" in out_check[0]["output"]

    # Save checkpoint -> restore into fresh agent2 -> plan preserved intact!
    saved = agent1.save_checkpoint()
    agent2 = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        checkpoint_store=ckpts,
        workspace_root_for_editor=str(tmp_path),
        task_id="plan_ckpt_task",
        step_limit=5,
        system_template="STATIC_SYS",
        instance_template="{{task}}",
    )
    loaded = ckpts.load("plan_ckpt_task", saved.checkpoint_id)
    assert "execution_plan" in loaded.context_state
    agent2.plan_manager.restore_state(loaded.context_state["execution_plan"])
    assert agent2.plan_manager.plan is not None
    assert agent2.plan_manager.plan.hypothesis == "Off-by-one eviction"
    assert agent2.plan_manager.plan.steps[0].status == "DONE"
