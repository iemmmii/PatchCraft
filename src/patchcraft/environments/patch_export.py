"""Deterministic, non-destructive Git patch export against a fixed base commit.

Uses an isolated temporary `GIT_INDEX_FILE` so the working repository's real `.git/index`
is never mutated while capturing:
  - Newly added untracked files
  - Modified and deleted files
  - Renames (`-M`) and executable permission / mode changes
  - Binary diffs (`--binary`)
  - In-task commits created by the agent (diffing working tree against fixed `base_commit`)

Also explicitly distinguishes clean no-op diffs (`ok=True, is_empty=True`) from missing
workspaces or git command failures (`ok=False, error=...`).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

_EXCLUDED_PATHSPECS: tuple[str, ...] = (
    ":(exclude).patchcraft_*",
    ":(exclude)**/.patchcraft_*",
    ":(exclude)__pycache__",
    ":(exclude)**/__pycache__/**",
    ":(exclude).pytest_cache",
    ":(exclude)**/.pytest_cache/**",
    ":(exclude).mypy_cache",
    ":(exclude)**/.mypy_cache/**",
    ":(exclude).ruff_cache",
    ":(exclude)**/.ruff_cache/**",
    ":(exclude)*.pyc",
    ":(exclude)**/*.pyc",
    ":(exclude)*.pyo",
    ":(exclude)**/*.pyo",
    ":(exclude)*.class",
    ":(exclude)**/*.class",
)


class PatchExportResult(BaseModel):
    ok: bool
    patch_text: str = ""
    base_commit: str = ""
    is_empty: bool = True
    has_binary: bool = False
    sha256: str = ""
    error: str = ""


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def capture_base_commit(repo_path: Path | str, *, ref: str = "HEAD") -> str | None:
    """Resolve and return the exact 40-char commit SHA at task start, or None if unavailable."""
    root = Path(repo_path)
    if not root.is_dir():
        return None
    res = _run_git(["rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=root)
    if res.returncode != 0:
        return None
    sha = res.stdout.strip()
    return sha or None


def verify_commit_exists(repo_path: Path | str, commit_sha: str) -> bool:
    """Check whether an immutable base_commit SHA still exists in the git workspace before resume/export."""
    root = Path(repo_path)
    if not root.is_dir() or not commit_sha or not commit_sha.strip():
        return False
    res = _run_git(["cat-file", "-e", f"{commit_sha.strip()}^{{commit}}"], cwd=root)
    return res.returncode == 0


def export_git_patch(
    repo_path: Path | str,
    *,
    base_ref: str = "HEAD",
    include_untracked: bool = True,
    timeout: int = 30,
) -> PatchExportResult:
    """Export a complete, re-applicable unified diff against fixed `base_ref` using an isolated index."""
    root = Path(repo_path)
    if not root.is_dir():
        return PatchExportResult(ok=False, error=f"Workspace directory does not exist: {root}")

    probe = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=root, timeout=timeout)
    if probe.returncode != 0 or probe.stdout.strip().lower() != "true":
        return PatchExportResult(
            ok=False,
            error=f"Workspace is not a valid git repository: {probe.stderr.strip() or root}",
        )

    base_res = _run_git(["rev-parse", "--verify", f"{base_ref}^{{commit}}"], cwd=root, timeout=timeout)
    if base_res.returncode != 0 or not base_res.stdout.strip():
        return PatchExportResult(
            ok=False,
            error=f"Unable to resolve base commit '{base_ref}': {base_res.stderr.strip()}",
        )
    base_commit = base_res.stdout.strip()

    with tempfile.TemporaryDirectory(prefix="pc_patch_idx_") as tmp_dir:
        tmp_index = Path(tmp_dir) / "index"
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = str(tmp_index)

        # Seed temp index from base_commit so deletions & renames relative to base_commit are exact
        rt = _run_git(["read-tree", base_commit], cwd=root, env=env, timeout=timeout)
        if rt.returncode != 0:
            return PatchExportResult(
                ok=False,
                base_commit=base_commit,
                error=f"git read-tree failed: {rt.stderr.strip()}",
            )

        if include_untracked:
            add_args = ["add", "-A", "--", ".", *_EXCLUDED_PATHSPECS]
        else:
            add_args = ["add", "-u", "--", ".", *_EXCLUDED_PATHSPECS]
        add_res = _run_git(add_args, cwd=root, env=env, timeout=timeout)
        if add_res.returncode != 0:
            return PatchExportResult(
                ok=False,
                base_commit=base_commit,
                error=f"git add failed during patch export: {add_res.stderr.strip()}",
            )

        diff_proc = subprocess.run(
            ["git", "diff", "--cached", "--binary", "-M", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/", base_commit],
            cwd=str(root),
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if diff_proc.returncode != 0:
            return PatchExportResult(
                ok=False,
                base_commit=base_commit,
                error=f"git diff failed during patch export: {diff_proc.stderr.decode('utf-8', errors='replace').strip()}",
            )

        patch_text = diff_proc.stdout.decode("utf-8", errors="replace")
        is_empty = not patch_text.strip()
        has_binary = "GIT binary patch" in patch_text or "Binary files " in patch_text
        digest = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()
        return PatchExportResult(
            ok=True,
            patch_text=patch_text,
            base_commit=base_commit,
            is_empty=is_empty,
            has_binary=has_binary,
            sha256=digest,
        )
