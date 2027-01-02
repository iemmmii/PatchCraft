"""Built-in clean-worktree independent patch verifier for PatchCraftRedisWorker (P0-1, F17, F20).

Runs the task's `verify_command` (and optional `regression_command`) on a fresh isolated
Git worktree checked out at the immutable `base_commit`:
  1. Confirms baseline behavior BEFORE applying the candidate patch (detecting `ALREADY_RESOLVED`
     when an empty diff already passes target tests on `base_commit`).
  2. Applies the candidate patch cleanly via `git apply --binary -`.
  3. Runs target verification + optional regression test suites and returns a structured,
     SHA-256-bound verification report suitable for CraftRuntime `VERIFICATION_REPORT` upload.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from patchcraft.contracts.command import TaskCommand
from patchcraft.environments.patch_export import PatchExportResult

VERIFIER_VERSION = "1.0"


def _run_shell_command(command: str, *, cwd: Path, timeout_sec: int = 120) -> tuple[int, str]:
    env = dict(os.environ)
    scripts_dir = str(Path(sys.executable).resolve().parent)
    env["PATH"] = f"{scripts_dir}{os.pathsep}{env.get('PATH', '')}"
    src_dir = cwd / "src"
    py_parts = [str(src_dir)] if src_dir.is_dir() else []
    py_parts.append(str(cwd))
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            shell=True,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return proc.returncode, out[-2000:]
    except subprocess.TimeoutExpired:
        return 124, f"Verification command timed out after {timeout_sec}s: {command}"


def run_default_patch_verification(
    cmd: TaskCommand,
    export_res: PatchExportResult,
    repo_path: Path | str,
    *,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Verify `export_res` on an isolated worktree checked out at `export_res.base_commit`."""
    ver_cfg = cmd.verification
    verify_cmd = (ver_cfg.verify_command or "").strip() if ver_cfg else ""
    regr_cmd = (ver_cfg.regression_command or "").strip() if ver_cfg else ""
    base_commit = export_res.base_commit
    env_label = f"python-{sys.version_info.major}.{sys.version_info.minor}/{platform.system()}"

    if not verify_cmd:
        return {
            "verified": False,
            "repair_verdict": "VERIFICATION_FAILED",
            "base_commit": base_commit,
            "patch_sha256": export_res.sha256,
            "verify_command": "",
            "verifier_version": VERIFIER_VERSION,
            "environment": env_label,
            "error": "No verify_command supplied for independent verification.",
        }

    repo = Path(repo_path).resolve()
    if not (repo / ".git").exists():
        return {
            "verified": False,
            "repair_verdict": "VERIFICATION_FAILED",
            "base_commit": base_commit,
            "patch_sha256": export_res.sha256,
            "verify_command": verify_cmd,
            "verifier_version": VERIFIER_VERSION,
            "environment": env_label,
            "error": f"Repository path is not a git repo: {repo}",
        }

    with tempfile.TemporaryDirectory(prefix="pc_verify_wt_") as tmp_dir:
        clean_wt = Path(tmp_dir) / "work"
        wt_add = subprocess.run(
            ["git", "worktree", "add", "--detach", str(clean_wt), base_commit],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if wt_add.returncode != 0:
            return {
                "verified": False,
                "repair_verdict": "VERIFICATION_FAILED",
                "base_commit": base_commit,
                "patch_sha256": export_res.sha256,
                "verify_command": verify_cmd,
                "verifier_version": VERIFIER_VERSION,
                "environment": env_label,
                "error": f"Failed creating verification worktree at {base_commit}: {wt_add.stderr.strip()}",
            }

        try:
            pre_rc, pre_out = _run_shell_command(verify_cmd, cwd=clean_wt, timeout_sec=timeout_sec)

            if export_res.is_empty:
                if pre_rc == 0:
                    return {
                        "verified": True,
                        "already_resolved": True,
                        "repair_verdict": "ALREADY_RESOLVED",
                        "base_commit": base_commit,
                        "patch_sha256": export_res.sha256,
                        "verify_command": verify_cmd,
                        "regression_command": regr_cmd,
                        "pre_test_exit_code": pre_rc,
                        "post_test_exit_code": pre_rc,
                        "verifier_version": VERIFIER_VERSION,
                        "environment": env_label,
                        "error": "",
                    }
                return {
                    "verified": False,
                    "already_resolved": False,
                    "repair_verdict": "NO_CHANGES",
                    "base_commit": base_commit,
                    "patch_sha256": export_res.sha256,
                    "verify_command": verify_cmd,
                    "pre_test_exit_code": pre_rc,
                    "post_test_exit_code": pre_rc,
                    "verifier_version": VERIFIER_VERSION,
                    "environment": env_label,
                    "error": f"Empty diff and baseline test still fails (rc={pre_rc}): {pre_out[:300]}",
                }

            apply_proc = subprocess.run(
                ["git", "apply", "--binary", "-"],
                input=export_res.patch_text.encode("utf-8"),
                cwd=str(clean_wt),
                capture_output=True,
                check=False,
            )
            if apply_proc.returncode != 0:
                apply_err = apply_proc.stderr.decode("utf-8", errors="replace").strip()
                return {
                    "verified": False,
                    "repair_verdict": "VERIFICATION_FAILED",
                    "base_commit": base_commit,
                    "patch_sha256": export_res.sha256,
                    "verify_command": verify_cmd,
                    "pre_test_exit_code": pre_rc,
                    "post_test_exit_code": apply_proc.returncode,
                    "verifier_version": VERIFIER_VERSION,
                    "environment": env_label,
                    "error": f"git apply failed on clean base_commit {base_commit}: {apply_err[:300]}",
                }

            post_rc, post_out = _run_shell_command(verify_cmd, cwd=clean_wt, timeout_sec=timeout_sec)
            regr_rc: int | None = None
            regr_out = ""
            if post_rc == 0 and regr_cmd:
                regr_rc, regr_out = _run_shell_command(regr_cmd, cwd=clean_wt, timeout_sec=timeout_sec)

            ok = post_rc == 0 and (regr_rc is None or regr_rc == 0)
            err_msg = ""
            if post_rc != 0:
                err_msg = f"Target verification failed (rc={post_rc}): {post_out[:300]}"
            elif regr_rc is not None and regr_rc != 0:
                err_msg = f"Regression test suite failed (rc={regr_rc}): {regr_out[:300]}"

            return {
                "verified": ok,
                "already_resolved": False,
                "repair_verdict": "VERIFIED" if ok else "VERIFICATION_FAILED",
                "base_commit": base_commit,
                "patch_sha256": export_res.sha256,
                "verify_command": verify_cmd,
                "regression_command": regr_cmd,
                "pre_test_exit_code": pre_rc,
                "post_test_exit_code": post_rc,
                "regression_exit_code": regr_rc,
                "verifier_version": VERIFIER_VERSION,
                "environment": env_label,
                "error": err_msg,
            }
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(clean_wt)],
                cwd=str(repo),
                capture_output=True,
                check=False,
            )
            subprocess.run(["git", "worktree", "prune"], cwd=str(repo), capture_output=True, check=False)
