from __future__ import annotations

import subprocess
from pathlib import Path

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.tools import WorkspaceSnapshotManager


def _init_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(root), check=True)
    (root / "app.py").write_text("def score(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (root / "util.py").write_text("FACTOR = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(root), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)


def test_workspace_snapshot_manager_save_diff_and_restore_without_polluting_git_log(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    head_before = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(tmp_path), check=True, capture_output=True, text=True).stdout.strip()

    mgr = WorkspaceSnapshotManager(tmp_path)
    # Apply an initial good change, snapshot it, then make a destructive dead-end edit + junk file
    (tmp_path / "app.py").write_text("def score(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    snap = mgr.save("good_v1")
    assert len(snap.tree_oid) == 40

    (tmp_path / "app.py").write_text("def score(x: int) -> int:\n    raise RuntimeError('broken')\n", encoding="utf-8")
    (tmp_path / "junk_temp.py").write_text("BROKEN = True\n", encoding="utf-8")
    (tmp_path / ".patchcraft_outputs").mkdir(exist_ok=True)
    (tmp_path / ".patchcraft_outputs" / "keep.log").write_text("keep me", encoding="utf-8")

    diff_txt = mgr.diff_since("good_v1")
    assert "RuntimeError('broken')" in diff_txt

    mgr.restore("good_v1")
    assert "return x * 2" in (tmp_path / "app.py").read_text(encoding="utf-8")
    assert not (tmp_path / "junk_temp.py").exists()
    assert (tmp_path / ".patchcraft_outputs" / "keep.log").is_file()

    # HEAD and git log must be untouched!
    head_after = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(tmp_path), check=True, capture_output=True, text=True).stdout.strip()
    assert head_after == head_before

    # Review #15 regression: verify WorkspaceSnapshotManager works inside an isolated GitWorktreeManager worktree (.git is a file)
    from patchcraft.environments.worktree import GitWorktreeManager

    wt_mgr = GitWorktreeManager(tmp_path, worktree_base_dir=tmp_path.parent / f"{tmp_path.name}_wts")
    with wt_mgr.session("snap_wt_check", base_ref="HEAD") as wt:
        assert (wt.worktree_path / ".git").is_file()
        wt_snap = WorkspaceSnapshotManager(wt.worktree_path)
        s0 = wt_snap.save("wt_clean")
        (wt.worktree_path / "app.py").write_text("BROKEN = 1\n", encoding="utf-8")
        wt_snap.restore("wt_clean")
        assert "return x + 1" in (wt.worktree_path / "app.py").read_text(encoding="utf-8")
        assert len(s0.tree_oid) == 40


def test_patchcraft_agent_auto_snapshots_before_batch_and_restores_via_virtual_cmd(tmp_path: Path) -> None:
    _init_repo(tmp_path)

    class _DummyModel:
        def query(self, messages):  # pragma: no cover
            raise NotImplementedError

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    agent = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        step_limit=5,
        system_template="sys",
        instance_template="{{task}}",
    )

    # 1. Batch edit auto-captures `auto_pre_batch_1` snapshot before mutating 2 files
    batch_cmd = (
        'patchcraft-apply-batch \'[{"path":"app.py","old_str":"return x + 1","new_str":"return x + 99"},'
        '{"path":"util.py","old_str":"FACTOR = 2","new_str":"FACTOR = 99"}]\''
    )
    out1 = agent.execute_actions({"extra": {"actions": [{"command": batch_cmd}]}})
    assert out1[0]["returncode"] == 0
    assert "auto_pre_batch_1" in out1[0]["output"]
    assert "FACTOR = 99" in (tmp_path / "util.py").read_text(encoding="utf-8")

    # 2. List snapshots shows auto_pre_batch_1
    out_list = agent.execute_actions({"extra": {"actions": [{"command": "patchcraft-snapshot list"}]}})
    assert out_list[0]["returncode"] == 0
    assert "auto_pre_batch_1" in out_list[0]["output"]

    # 3. Restore reverts BOTH files atomically in 1 step!
    out_rest = agent.execute_actions({"extra": {"actions": [{"command": "cd . && patchcraft-snapshot restore auto_pre_batch_1"}]}})
    assert out_rest[0]["returncode"] == 0
    assert "return x + 1" in (tmp_path / "app.py").read_text(encoding="utf-8")
    assert "FACTOR = 2" in (tmp_path / "util.py").read_text(encoding="utf-8")
