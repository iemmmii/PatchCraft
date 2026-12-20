from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Protocol

from patchcraft.contracts.checkpoint import CheckpointState


class CheckpointStore(Protocol):
    """Protocol for persisting and reloading pure-JSON CheckpointState snapshots."""

    def save(self, state: CheckpointState) -> str: ...

    def load(self, task_id: str, checkpoint_id: str) -> CheckpointState: ...

    def load_latest(self, task_id: str) -> CheckpointState | None: ...

    def list_checkpoints(self, task_id: str) -> list[str]: ...


class LocalFileCheckpointStore:
    """Atomic local-disk CheckpointStore for standalone CLI / Eval runs."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _task_dir(self, task_id: str) -> Path:
        safe_id = task_id.replace("/", "_").replace("\\", "_")
        path = self.root_dir / safe_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _atomic_write_text(self, target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=".json")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def save(self, state: CheckpointState) -> str:
        task_dir = self._task_dir(state.task_id)
        ckpt_path = task_dir / f"{state.checkpoint_id}.json"
        self._atomic_write_text(ckpt_path, state.model_dump_json(indent=2))
        self._atomic_write_text(task_dir / "LATEST", state.checkpoint_id)
        return state.checkpoint_id

    def load(self, task_id: str, checkpoint_id: str) -> CheckpointState:
        ckpt_path = self._task_dir(task_id) / f"{checkpoint_id}.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return CheckpointState.model_validate_json(ckpt_path.read_text(encoding="utf-8"))

    def load_latest(self, task_id: str) -> CheckpointState | None:
        latest_file = self._task_dir(task_id) / "LATEST"
        if not latest_file.exists():
            return None
        latest_id = latest_file.read_text(encoding="utf-8").strip()
        if not latest_id:
            return None
        return self.load(task_id, latest_id)

    def list_checkpoints(self, task_id: str) -> list[str]:
        task_dir = self._task_dir(task_id)
        return sorted(p.stem for p in task_dir.glob("*.json"))
