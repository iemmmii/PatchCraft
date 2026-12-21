from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class WorkspaceSnapshot(BaseModel):
    label: str
    tree_oid: str
    created_at: str
    files_tracked: int = 0


class WorkspaceSnapshotManager:
    """Non-destructive pure-Git working-tree snapshot manager using isolated temporary index files.

    Captures exact workspace tree OIDs via `GIT_INDEX_FILE` + `git write-tree` without touching
    `HEAD`, branch history, `git stash`, or the repository's real staging area. Enables instant
    1-step backtracking when speculative multi-file edits regress tests.
    """

    _PRESERVE_DIRS = (".patchcraft_outputs", ".patchcraft_backups")

    def __init__(self, workspace_root: Path | str) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._snapshots: dict[str, WorkspaceSnapshot] = {}
        self._order: list[str] = []

    def is_git_repo(self) -> bool:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"

    def _run_git(self, args: list[str], *, env_override: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        if env_override:
            env.update(env_override)
        return subprocess.run(
            ["git", *args],
            cwd=str(self.workspace_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    @staticmethod
    def _validate_label(label: str) -> str:
        clean = label.strip().strip("'\"")
        if not _LABEL_RE.match(clean):
            raise ValueError(f"Invalid snapshot label '{label}': use 1..64 chars matching [A-Za-z0-9_.-]")
        return clean

    def save(self, label: str) -> WorkspaceSnapshot:
        """Capture current working tree (tracked + untracked minus PatchCraft scratch dirs) into a git tree OID."""
        clean = self._validate_label(label)
        if not self.is_git_repo():
            raise RuntimeError(f"Workspace is not a git repository: {self.workspace_root}")

        with tempfile.TemporaryDirectory(prefix="pc_git_idx_") as tmp_dir:
            tmp_index = Path(tmp_dir) / "index"
            idx_path_res = self._run_git(["rev-parse", "--git-path", "index"])
            if idx_path_res.returncode == 0 and idx_path_res.stdout.strip():
                raw_idx = Path(idx_path_res.stdout.strip())
                real_index = raw_idx if raw_idx.is_absolute() else (self.workspace_root / raw_idx)
                if real_index.is_file():
                    shutil.copy2(real_index, tmp_index)

            idx_env = {"GIT_INDEX_FILE": str(tmp_index)}
            add_args = ["add", "-A", "--", "."]
            for skip in self._PRESERVE_DIRS:
                add_args.append(f":(exclude){skip}")
            add_args.extend([":(exclude)__pycache__", ":(exclude).pytest_cache"])
            add_res = self._run_git(add_args, env_override=idx_env)
            if add_res.returncode != 0:
                raise RuntimeError(f"git add failed during snapshot: {add_res.stderr.strip()}")

            tree_res = self._run_git(["write-tree"], env_override=idx_env)
            if tree_res.returncode != 0:
                raise RuntimeError(f"git write-tree failed: {tree_res.stderr.strip()}")
            tree_oid = tree_res.stdout.strip()

            ls_res = self._run_git(["ls-files"], env_override=idx_env)
            tracked = len([ln for ln in ls_res.stdout.splitlines() if ln.strip()]) if ls_res.returncode == 0 else 0

        snap = WorkspaceSnapshot(
            label=clean,
            tree_oid=tree_oid,
            created_at=datetime.now(timezone.utc).isoformat(),
            files_tracked=tracked,
        )
        if clean not in self._snapshots:
            self._order.append(clean)
        self._snapshots[clean] = snap
        return snap

    def list_snapshots(self) -> list[WorkspaceSnapshot]:
        return [self._snapshots[lbl] for lbl in self._order if lbl in self._snapshots]

    def diff_since(self, label: str) -> str:
        clean = self._validate_label(label)
        snap = self._snapshots.get(clean)
        if snap is None:
            raise KeyError(f"Unknown snapshot label: '{clean}'")
        res = self._run_git(["diff", snap.tree_oid])
        if res.returncode != 0:
            raise RuntimeError(f"git diff failed for snapshot '{clean}': {res.stderr.strip()}")
        return res.stdout

    def restore(self, label: str) -> WorkspaceSnapshot:
        """Restore working tree to the exact state captured in `label`, removing files created after it."""
        clean = self._validate_label(label)
        snap = self._snapshots.get(clean)
        if snap is None:
            raise KeyError(f"Unknown snapshot label: '{clean}'")

        reset_res = self._run_git(["read-tree", "--reset", "-u", snap.tree_oid])
        if reset_res.returncode != 0:
            raise RuntimeError(f"git read-tree restore failed: {reset_res.stderr.strip()}")

        clean_args = ["clean", "-fd"]
        for keep in self._PRESERVE_DIRS:
            clean_args.extend(["-e", keep])
        self._run_git(clean_args)

        # Keep real index aligned with HEAD so `git diff` reflects working-tree diff vs HEAD cleanly
        head_check = self._run_git(["rev-parse", "--verify", "HEAD"])
        if head_check.returncode == 0:
            self._run_git(["reset", "--mixed", "HEAD"])
        return snap

    def format_list(self) -> str:
        snaps = self.list_snapshots()
        if not snaps:
            return "[WORKSPACE SNAPSHOTS] (none saved)"
        lines = ["[WORKSPACE SNAPSHOTS]"]
        for s in snaps:
            lines.append(f"- {s.label}: tree={s.tree_oid[:12]} ({s.files_tracked} files, saved {s.created_at})")
        return "\n".join(lines)
