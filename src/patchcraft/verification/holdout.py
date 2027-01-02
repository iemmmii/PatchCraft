from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.worktree import GitWorktreeManager

_DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")


def parse_diff_stats(patch_text: str) -> tuple[list[str], int, int]:
    """Extract touched relative file paths, added line count, and deleted line count from a unified diff."""
    touched: list[str] = []
    added = 0
    deleted = 0
    for line in patch_text.splitlines():
        m = _DIFF_HEADER_RE.match(line)
        if m:
            path = m.group(2).strip()
            if path not in touched:
                touched.append(path)
            continue
        if line.startswith("+++ ") or line.startswith("--- ") or line.startswith("@@ "):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return touched, added, deleted


def is_test_path(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/").lower()
    name = normalized.rsplit("/", 1)[-1]
    if "/tests/" in f"/{normalized}" or normalized.startswith("tests/") or "/test/" in f"/{normalized}":
        return True
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name.endswith("_test.go")
        or name.endswith("test.java")
        or name.endswith(".spec.ts")
        or name.endswith(".test.ts")
    )


class PatchVerificationResult(BaseModel):
    """Structured result of SWE-bench-style isolated holdout verification."""

    resolved: bool
    patch_applies_cleanly: bool
    touched_files: list[str] = Field(default_factory=list)
    disallowed_test_edits: list[str] = Field(default_factory=list)
    diff_added_lines: int = 0
    diff_deleted_lines: int = 0
    total_churn: int = 0
    test_returncode: int = -1
    test_output: str = ""
    error: str = ""


class HoldoutPatchVerifier:
    """SWE-bench-style verifier applying a candidate patch into a clean Git worktree and running holdout tests."""

    def __init__(self, worktree_base_dir: Path | str | None = None) -> None:
        self.worktree_base_dir = Path(worktree_base_dir).resolve() if worktree_base_dir else None

    def verify(
        self,
        repo_root: Path | str,
        model_patch: str,
        *,
        verify_command: str,
        base_ref: str = "HEAD",
        holdout_test_patch: str = "",
        disallow_test_edits: bool = True,
        timeout_sec: int = 60,
        env: dict[str, str] | None = None,
        task_id: str = "verify",
    ) -> PatchVerificationResult:
        touched, added, deleted = parse_diff_stats(model_patch)
        churn = added + deleted
        if not model_patch.strip():
            return PatchVerificationResult(
                resolved=False,
                patch_applies_cleanly=False,
                error="Empty model patch.",
            )

        disallowed = [p for p in touched if disallow_test_edits and is_test_path(p)]
        if disallowed:
            return PatchVerificationResult(
                resolved=False,
                patch_applies_cleanly=True,
                touched_files=touched,
                disallowed_test_edits=disallowed,
                diff_added_lines=added,
                diff_deleted_lines=deleted,
                total_churn=churn,
                error=f"Disallowed modifications to test files: {', '.join(disallowed)}",
            )

        manager = GitWorktreeManager(repo_root, worktree_base_dir=self.worktree_base_dir)
        with manager.session(f"{task_id}_verify", base_ref=base_ref) as wt:
            apply_res = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=model_patch,
                cwd=str(wt.worktree_path),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if apply_res.returncode != 0:
                return PatchVerificationResult(
                    resolved=False,
                    patch_applies_cleanly=False,
                    touched_files=touched,
                    diff_added_lines=added,
                    diff_deleted_lines=deleted,
                    total_churn=churn,
                    error=f"git apply failed: {apply_res.stderr.strip() or apply_res.stdout.strip()}",
                )

            if holdout_test_patch.strip():
                holdout_res = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    input=holdout_test_patch,
                    cwd=str(wt.worktree_path),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if holdout_res.returncode != 0:
                    return PatchVerificationResult(
                        resolved=False,
                        patch_applies_cleanly=True,
                        touched_files=touched,
                        diff_added_lines=added,
                        diff_deleted_lines=deleted,
                        total_churn=churn,
                        error=f"Holdout test patch failed to apply: {holdout_res.stderr.strip()}",
                    )

            exec_env = LocalWorkspaceEnvironment(cwd=str(wt.worktree_path), timeout=timeout_sec, env=env or {})
            out = exec_env.execute({"command": verify_command})
            rc = int(out.get("returncode", 1))
            output_text = str(out.get("output", ""))
            return PatchVerificationResult(
                resolved=(rc == 0),
                patch_applies_cleanly=True,
                touched_files=touched,
                diff_added_lines=added,
                diff_deleted_lines=deleted,
                total_churn=churn,
                test_returncode=rc,
                test_output=output_text[-4000:],
            )
