from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft import LocalFileCheckpointStore, LocalWorkspaceEnvironment, PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.eval import TrajectoryReplayVerifier


def _init_sample_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(repo_dir), check=True)
    (repo_dir / "math_ops.py").write_text("def sub(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


def test_deterministic_trajectory_replay_reproduces_exact_patch_and_detects_drift(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_sample_repo(repo)
    work = tmp_path / "work"
    _init_sample_repo(work)
    ckpts = LocalFileCheckpointStore(tmp_path / "ckpts")

    class _OriginalModel:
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
                    "content": "Fix sub via structured edit",
                    "extra": {
                        "cost": 0.01,
                        "actions": [
                            {
                                "command": 'patchcraft-edit {"path": "math_ops.py", "old_str": "return a + b", "new_str": "return a - b"}'
                            }
                        ],
                    },
                }
            return {
                "role": "assistant",
                "content": "Submit",
                "extra": {
                    "cost": 0.01,
                    "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nfixed sub"}],
                },
            }

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    agent = PatchCraftAgent(
        model=_OriginalModel(),
        env=LocalWorkspaceEnvironment(cwd=str(work)),
        checkpoint_store=ckpts,
        workspace_root_for_editor=str(work),
        task_id="golden_sub_fix",
        step_limit=6,
        system_template="sys",
        instance_template="{{task}}",
    )
    res = agent.run("fix sub")
    assert res["exit_status"] == "Submitted"

    golden_diff = subprocess.run(
        ["git", "diff"], cwd=str(work), capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    ckpt_files = sorted((tmp_path / "ckpts").rglob("*.json"))
    assert ckpt_files
    final_ckpt = ckpt_files[-1]

    # 1. Replay against untouched `repo` reproduces identical SHA-256 diff with $0 API cost & zero mutation of `repo`
    rep = TrajectoryReplayVerifier().replay_checkpoint(final_ckpt, repo, expected_patch=golden_diff)
    assert rep.passed is True
    assert rep.status_matched is True
    assert rep.patch_matched is True
    assert rep.turns_aligned is True
    assert rep.api_cost_usd == 0.0
    assert "return a + b" in (repo / "math_ops.py").read_text(encoding="utf-8")

    # 2. Tampered expected patch triggers SHA-256 parity failure!
    bad_rep = TrajectoryReplayVerifier().replay_checkpoint(
        final_ckpt, repo, expected_patch=golden_diff.replace("return a - b", "return a * b")
    )
    assert bad_rep.passed is False
    assert bad_rep.patch_matched is False

    # 3. CLI `patchcraft replay` works end-to-end with `--assert-patch` and `--json`
    golden_file = tmp_path / "golden.diff"
    golden_file.write_text(golden_diff, encoding="utf-8")
    cli_res = CliRunner().invoke(
        app, ["replay", str(final_ckpt), "--repo", str(repo), "--assert-patch", str(golden_file), "--json"]
    )
    assert cli_res.exit_code == 0, cli_res.output
    data = json.loads(cli_res.output)
    assert data["passed"] is True and data["api_cost_usd"] == 0.0


def test_submission_guard_ignores_nested_pycache_under_tests_directory(tmp_path: Path) -> None:
    from patchcraft.guards import SubmissionGuard, SubmissionGuardConfig

    _init_sample_repo(tmp_path)
    (tmp_path / "tests" / "__pycache__").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests" / "__pycache__" / "test_x.cpython-313.pyc").write_bytes(b"\x00\x01")
    (tmp_path / "math_ops.py").write_text("def sub(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    verdict = SubmissionGuard(tmp_path, SubmissionGuardConfig(enabled=True, disallow_test_edits=True)).validate()
    assert verdict.allowed is True
    assert verdict.touched_files == ["math_ops.py"]
