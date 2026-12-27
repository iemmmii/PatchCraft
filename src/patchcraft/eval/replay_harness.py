from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.contracts.checkpoint import CheckpointState
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.worktree import GitWorktreeManager
from patchcraft.guards.submission import SubmissionGuardConfig

_INDEX_LINE_RE = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+(?: \d+)?$", re.MULTILINE)


def normalize_patch_for_hash(diff_text: str) -> str:
    """Normalize line endings and volatile git blob-index lines for deterministic patch SHA-256 parity."""
    normalized = (diff_text or "").replace("\r\n", "\n").strip()
    normalized = _INDEX_LINE_RE.sub("index <normalized>", normalized)
    return normalized


def compute_patch_sha256(diff_text: str) -> str:
    return hashlib.sha256(normalize_patch_for_hash(diff_text).encode("utf-8")).hexdigest()


class RecordedTrajectoryModel:
    """Zero-cost deterministic offline model replaying recorded PatchCraft assistant turns.

    Enables CI regression verification of agent tool execution, file editors, policy guards,
    and submission guards against live Git worktrees with 0 network calls and $0.00 LLM cost.
    """

    context_window: int = 128_000

    def __init__(self, assistant_turns: list[dict[str, Any]]) -> None:
        self._turns: list[dict[str, Any]] = [self._sanitize_turn(t) for t in assistant_turns]
        self._cursor: int = 0
        self.replayed_calls: int = 0

    @staticmethod
    def _sanitize_turn(msg: dict[str, Any]) -> dict[str, Any]:
        extra = dict(msg.get("extra") or {})
        extra["cost"] = 0.0
        extra["replayed"] = True
        return {
            "role": "assistant",
            "content": msg.get("content", ""),
            "extra": extra,
        }

    @classmethod
    def from_checkpoint(cls, state: CheckpointState) -> RecordedTrajectoryModel:
        turns = [m for m in state.messages if isinstance(m, dict) and m.get("role") == "assistant"]
        return cls(turns)

    @classmethod
    def from_checkpoint_file(cls, path: Path | str) -> tuple[CheckpointState, RecordedTrajectoryModel]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        state = CheckpointState.model_validate(raw)
        return state, cls.from_checkpoint(state)

    @property
    def total_recorded_turns(self) -> int:
        return len(self._turns)

    def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if self._cursor >= len(self._turns):
            return {
                "role": "assistant",
                "content": "[REPLAY EXHAUSTED]",
                "extra": {
                    "cost": 0.0,
                    "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nreplay_exhausted"}],
                },
            }
        turn = dict(self._turns[self._cursor])
        self._cursor += 1
        self.replayed_calls += 1
        return turn

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return kwargs

    def format_observation_messages(
        self,
        message: dict[str, Any],
        outputs: list[dict[str, Any]],
        template_vars: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": str(o.get("output", "")),
                "output": str(o.get("output", "")),
                "returncode": int(o.get("returncode", 0)),
            }
            for o in outputs
        ]

    def get_template_vars(self) -> dict[str, Any]:
        return {"model_name": "recorded-trajectory-replay"}

    def serialize(self) -> dict[str, Any]:
        return {"info": {"config": {"model_type": "RecordedTrajectoryModel"}}}


class ReplayReport(BaseModel):
    source_task_id: str
    expected_status: str
    replayed_exit_status: str
    status_matched: bool
    recorded_turns: int
    replayed_turns: int
    turns_aligned: bool
    replayed_patch_sha256: str
    expected_patch_sha256: str | None = None
    patch_matched: bool = True
    replayed_diff: str = ""
    wall_time_sec: float = 0.0
    api_cost_usd: float = 0.0
    passed: bool = False
    error: str = ""

    def format_text(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"[TRAJECTORY REPLAY: {verdict}] task={self.source_task_id}",
            f"  Status        : expected={self.expected_status} | replayed={self.replayed_exit_status} (matched={self.status_matched})",
            f"  Turns         : {self.replayed_turns}/{self.recorded_turns} (aligned={self.turns_aligned}) | Wall: {self.wall_time_sec:.3f}s | API Cost: $0.00",
            f"  Patch SHA-256 : {self.replayed_patch_sha256[:16]}...",
        ]
        if self.expected_patch_sha256:
            lines.append(
                f"  Expected Hash : {self.expected_patch_sha256[:16]}... (matched={self.patch_matched})"
            )
        if self.error:
            lines.append(f"  Error         : {self.error}")
        return "\n".join(lines)


class TrajectoryReplayVerifier:
    """Replays a saved PatchCraft CheckpointState deterministically inside an isolated Git worktree."""

    def replay_checkpoint(
        self,
        checkpoint_path: Path | str,
        repo_dir: Path | str,
        *,
        expected_patch: str | None = None,
        submission_guard: SubmissionGuardConfig | None = None,
        base_ref: str = "HEAD",
        env: dict[str, str] | None = None,
    ) -> ReplayReport:
        started = time.perf_counter()
        state, replay_model = RecordedTrajectoryModel.from_checkpoint_file(checkpoint_path)
        expected_status = "Submitted" if state.status.value == "COMPLETED" else state.status.value

        with tempfile.TemporaryDirectory(prefix="pc_replay_wt_") as tmp_dir:
            wt_mgr = GitWorktreeManager(Path(repo_dir).resolve(), worktree_base_dir=Path(tmp_dir))
            with wt_mgr.session("replay", base_ref=base_ref) as wt:
                exec_env = LocalWorkspaceEnvironment(cwd=str(wt.worktree_path), timeout=30, env=env or {})
                agent = PatchCraftAgent(
                    model=replay_model,
                    env=exec_env,
                    task_id=f"{state.task_id}_replay",
                    step_limit=max(5, replay_model.total_recorded_turns + 2),
                    cost_limit=0.0,
                    enable_repo_map=False,
                    workspace_root_for_editor=str(wt.worktree_path),
                    submission_guard=submission_guard or SubmissionGuardConfig(enabled=False),
                    system_template="REPLAY_SYSTEM",
                    instance_template="{{ task }}",
                    context={"context_class": "full"},
                )
                try:
                    result = agent.run("deterministic offline trajectory replay")
                    exit_status = str(result.get("exit_status", ""))
                    error_msg = ""
                except Exception as exc:
                    exit_status = type(exc).__name__
                    error_msg = str(exc)

                # Track newly created untracked files cleanly so exported unified diff includes them
                status_proc = subprocess.run(
                    ["git", "status", "--porcelain", "-uall"],
                    cwd=str(wt.worktree_path),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                for line in status_proc.stdout.splitlines():
                    if line.startswith("?? "):
                        rel_new = line[3:].strip().strip('"').replace("\\", "/")
                        parts = [p for p in rel_new.rstrip("/").split("/") if p]
                        if (
                            rel_new
                            and not rel_new.endswith((".pyc", ".pyo", ".class"))
                            and not any(
                                p in ("__pycache__", ".pytest_cache", ".mypy_cache", "node_modules")
                                or p.startswith(".patchcraft")
                                for p in parts
                            )
                        ):
                            subprocess.run(["git", "add", "-N", rel_new], cwd=str(wt.worktree_path), check=False)

                replayed_diff = wt_mgr.export_patch(wt.worktree_path)

        replayed_hash = compute_patch_sha256(replayed_diff)
        expected_hash = compute_patch_sha256(expected_patch) if expected_patch is not None else None
        patch_matched = (replayed_hash == expected_hash) if expected_hash is not None else True
        status_matched = exit_status == expected_status
        turns_aligned = replay_model.replayed_calls == replay_model.total_recorded_turns
        passed = status_matched and patch_matched and not error_msg

        return ReplayReport(
            source_task_id=state.task_id,
            expected_status=expected_status,
            replayed_exit_status=exit_status,
            status_matched=status_matched,
            recorded_turns=replay_model.total_recorded_turns,
            replayed_turns=replay_model.replayed_calls,
            turns_aligned=turns_aligned,
            replayed_patch_sha256=replayed_hash,
            expected_patch_sha256=expected_hash,
            patch_matched=patch_matched,
            replayed_diff=replayed_diff,
            wall_time_sec=round(time.perf_counter() - started, 3),
            api_cost_usd=0.0,
            passed=passed,
            error=error_msg,
        )
