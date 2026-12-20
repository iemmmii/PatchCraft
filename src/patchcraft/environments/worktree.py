from __future__ import annotations

import re
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_REPO_LOCKS_GUARD = threading.Lock()
_REPO_LOCKS: dict[Path, threading.Lock] = {}


def _lock_for_repo(repo_root: Path) -> threading.Lock:
    with _REPO_LOCKS_GUARD:
        lock = _REPO_LOCKS.get(repo_root)
        if lock is None:
            lock = threading.Lock()
            _REPO_LOCKS[repo_root] = lock
        return lock


@dataclass(frozen=True)
class WorktreeSession:
    """Represents an isolated git worktree checked out for a single agent task or candidate run."""

    task_id: str
    repo_root: Path
    worktree_path: Path
    base_ref: str


class GitWorktreeManager:
    """Manages isolated Git worktrees for concurrent PatchCraft agents without polluting the primary checkout."""

    def __init__(self, repo_root: Path | str, *, worktree_base_dir: Path | str | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.worktree_base_dir = (
            Path(worktree_base_dir).resolve()
            if worktree_base_dir is not None
            else (self.repo_root.parent / f".{self.repo_root.name}_patchcraft_worktrees").resolve()
        )

    def _run_git(self, args: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=check,
        )

    @staticmethod
    def _sanitize_task_id(task_id: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id).strip("._-")
        return cleaned or "task"

    def create_worktree(self, task_id: str, *, base_ref: str = "HEAD") -> WorktreeSession:
        self.worktree_base_dir.mkdir(parents=True, exist_ok=True)
        wt_path = (self.worktree_base_dir / self._sanitize_task_id(task_id)).resolve()
        with _lock_for_repo(self.repo_root):
            if wt_path.exists():
                self._cleanup_unlocked(wt_path)
            self._run_git(["worktree", "add", "--detach", str(wt_path), base_ref])
        return WorktreeSession(
            task_id=task_id,
            repo_root=self.repo_root,
            worktree_path=wt_path,
            base_ref=base_ref,
        )

    def changed_files(self, worktree_path: Path | str) -> list[str]:
        wt = Path(worktree_path).resolve()
        res = self._run_git(["status", "--porcelain"], cwd=wt)
        files: list[str] = []
        for line in res.stdout.splitlines():
            if len(line) >= 4:
                path_part = line[3:].strip()
                if " -> " in path_part:
                    path_part = path_part.split(" -> ", 1)[1].strip()
                files.append(path_part)
        return files

    @staticmethod
    def _is_build_artifact(rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/")
        parts = set(norm.split("/"))
        ignored_dirs = {
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".patchcraft_backups",
            "node_modules",
            "target",
        }
        if parts & ignored_dirs:
            return True
        if norm.startswith(".patchcraft_"):
            return True
        return norm.endswith((".pyc", ".pyo", ".class", ".o", ".tmp"))

    def export_patch(self, worktree_path: Path | str, *, include_untracked: bool = True) -> str:
        """Export a clean unified git diff against HEAD suitable for SWE-bench or PR submission."""
        wt = Path(worktree_path).resolve()
        if include_untracked:
            untracked = self._run_git(["ls-files", "--others", "--exclude-standard"], cwd=wt).stdout.splitlines()
            for rel in untracked:
                rel_clean = rel.strip()
                if rel_clean and not self._is_build_artifact(rel_clean):
                    self._run_git(["add", "-N", "--", rel_clean], cwd=wt)
        diff_res = self._run_git(["diff", "HEAD"], cwd=wt)
        return diff_res.stdout

    def _cleanup_unlocked(self, wt: Path) -> None:
        self._run_git(["worktree", "remove", "--force", str(wt)], check=False)
        if wt.exists():
            shutil.rmtree(wt, ignore_errors=True)
        self._run_git(["worktree", "prune"], check=False)

    def cleanup_worktree(self, worktree_path: Path | str) -> None:
        wt = Path(worktree_path).resolve()
        with _lock_for_repo(self.repo_root):
            self._cleanup_unlocked(wt)

    @contextmanager
    def session(self, task_id: str, *, base_ref: str = "HEAD") -> Iterator[WorktreeSession]:
        wt = self.create_worktree(task_id, base_ref=base_ref)
        try:
            yield wt
        finally:
            self.cleanup_worktree(wt.worktree_path)
