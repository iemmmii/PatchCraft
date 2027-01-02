"""Built-in clean-worktree independent patch verifier for PatchCraftRedisWorker (P0-1, F17, F20, F25, F26).

Runs the task's managed `verify_command` (and optional `regression_command`) on a fresh isolated
Git worktree checked out at the immutable `base_commit`:
  1. Validates commands against the managed verification allowlist & shell-injection policy (P0 #4).
  2. Confirms baseline behavior BEFORE applying the candidate patch, strictly distinguishing:
     - `VERIFIED_FIX` (reproducible baseline failure -> patch applies cleanly -> target & mandatory regression pass),
     - `BASELINE_ALREADY_PASSING` (non-empty patch but baseline target test already exited 0 -> F25 rejected),
     - `ENV_ERROR` (timeout `124`, command-not-found `127`/`9009`, pytest no-tests-collected `5`, missing test runner -> F25 rejected),
     - `ALREADY_RESOLVED` (empty diff + baseline target test exits 0 + mandatory regression ALSO exits 0 -> F26 enforced),
     - `NO_CHANGES` (empty diff + baseline test fails),
     - `REGRESSION_FAILED` / `TARGET_TEST_FAILED` / `APPLY_FAILED` / `COMMAND_REJECTED`.
  3. Produces raw, SHA-256-bound execution evidence for CraftRuntime (`VERIFICATION_REPORT`) so Java
     acts as the single authoritative business verdict evaluator.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from patchcraft.contracts.command import TaskCommand
from patchcraft.environments.patch_export import PatchExportResult

VERIFIER_VERSION = "1.1"
MAX_VERIFICATION_CMD_LEN = 512

_ALLOWED_EXECUTABLES = frozenset({
    "pytest", "py.test", "python", "python3",
    "mvn", "mvnw", "gradle", "gradlew", "javac", "java",
    "npm", "pnpm", "yarn", "npx", "vitest", "jest", "tsc",
    "go", "cargo", "ctest", "make", "dotnet", "unittest", "mkdir",
})

_FORBIDDEN_SHELL_SYNTAX_RE = re.compile(r"[\r\n\x00;`<>]|\$\(|\|\||\|")
_FORBIDDEN_HIGH_RISK_RE = re.compile(
    r"(?:\brm\s+-[a-z]*[rf]|\bcurl\b|\bwget\b|\bnc\b|\bnetcat\b|"
    r"\bsudo\b|\bchmod\b|\bchown\b|\bgit\s+push\b|\beval\b|"
    r"169\.254\.169\.254|metadata\.google\.internal|/etc/passwd|/etc/shadow|"
    r"\b(?:sh|bash|zsh|cmd|powershell|pwsh)\s+-c\b|"
    r"\bpython3?(?:\.exe)?\s+(?:-[a-zA-Z]+\s+)*-c\b|"
    r"\bnode(?:\.exe)?\s+-e\b)",
    re.IGNORECASE,
)

_ENV_ERROR_OUTPUT_RE = re.compile(
    r"(?:command not found|is not recognized as an internal or external command|"
    r"No module named ['\"]?(?:pytest|unittest)['\"]?|"
    r"collected 0 items|no tests ran|ran 0 tests in|"
    r"Could not find or load main class|Error: Could not find or load main class|"
    r"No such file or directory: ['\"]?(?:pytest|mvn|gradle|java|javac))",
    re.IGNORECASE,
)


def _extract_executable_basename(segment: str) -> str:
    s = segment.strip()
    if s.startswith('"'):
        end = s.find('"', 1)
        token = s[1:end] if end > 1 else s[1:]
    elif s.startswith("'"):
        end = s.find("'", 1)
        token = s[1:end] if end > 1 else s[1:]
    else:
        token = s.split(None, 1)[0] if s else ""
    base = token.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
    for ext in (".exe", ".cmd", ".bat", ".sh"):
        if base.endswith(ext) and len(base) > len(ext):
            base = base[: -len(ext)]
    return base


def validate_verification_command(command: str, *, field_name: str = "verify_command") -> tuple[bool, str]:
    """Validate managed verification command against shell injection, exfil, and non-allowlisted binaries (P0 #4)."""
    cmd = (command or "").strip()
    if not cmd:
        return True, ""
    if len(cmd) > MAX_VERIFICATION_CMD_LEN:
        return False, f"{field_name} exceeds max length of {MAX_VERIFICATION_CMD_LEN} chars"
    if _FORBIDDEN_SHELL_SYNTAX_RE.search(cmd):
        return False, f"{field_name} contains forbidden shell control operators (allowed chain operator: '&&' only)"
    if _FORBIDDEN_HIGH_RISK_RE.search(cmd):
        return False, f"{field_name} contains disallowed high-risk command or inline execution pattern"
    for seg in cmd.split("&&"):
        trimmed = seg.strip()
        if not trimmed:
            return False, f"{field_name} contains an empty '&&' segment"
        exe = _extract_executable_basename(trimmed)
        if exe not in _ALLOWED_EXECUTABLES:
            return False, f"{field_name} executable '{exe}' is not in the managed verification allowlist"
    return True, ""


def _classify_run_env_error(returncode: int, output: str) -> str | None:
    """Detect non-defect execution anomalies (timeout, missing binary, 0 tests collected, missing test runner)."""
    if returncode == 124:
        return "command_timeout"
    if returncode in (127, 9009):
        return "command_not_found"
    if returncode == 5:
        return "no_tests_collected"
    m = _ENV_ERROR_OUTPUT_RE.search(output or "")
    if m:
        matched = m.group(0).lower()
        if "collected 0" in matched or "no tests ran" in matched or "ran 0 tests" in matched:
            return "no_tests_collected"
        if "no module named" in matched or "could not find or load main class" in matched:
            return "missing_test_dependency"
        return "command_not_found"
    return None


def is_docker_daemon_available(*, docker_bin: str = "docker", timeout_sec: int = 5) -> bool:
    """Probe whether a reachable Docker Engine daemon is running for isolated container verification (F55)."""
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


class DockerContainerVerificationRunner:
    """Minimal hardened Docker container runner for isolated patch verification (WAVE2_REVIEW §4.2, F55).

    Mounts the detached clean worktree into `/workspace`, disables network (`--network none`),
    drops Linux capabilities (`--cap-drop ALL`), blocks privilege escalation (`--security-opt no-new-privileges`),
    enforces bounded timeout, and guarantees container cleanup via `docker rm -f` on timeout/exit.
    """

    def __init__(
        self,
        image: str = "python:3.12-slim",
        *,
        docker_bin: str = "docker",
        cpus: str = "1.0",
        memory: str = "1024m",
        pids_limit: int = 256,
        network_mode: str = "none",
        extra_env: dict[str, str] | None = None,
        subprocess_runner: Any | None = None,
    ) -> None:
        self.image = image
        self.docker_bin = docker_bin
        self.cpus = cpus
        self.memory = memory
        self.pids_limit = max(32, int(pids_limit))
        self.network_mode = network_mode
        self.extra_env = dict(extra_env or {})
        self._runner = subprocess_runner or subprocess.run
        self.last_container_name: str = ""
        self.commands_executed: list[list[str]] = []
        self.cleanup_calls: list[str] = []

    def build_docker_args(self, command_str: str, worktree_dir: Path, container_name: str) -> list[str]:
        mount_src = str(Path(worktree_dir).resolve())
        args = [
            self.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            self.network_mode,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--cpus",
            self.cpus,
            "--memory",
            self.memory,
            "--pids-limit",
            str(self.pids_limit),
            "--label",
            "managed-by=patchcraft-verifier",
            "-v",
            f"{mount_src}:/workspace",
            "-w",
            "/workspace",
        ]
        merged_env = {"PYTHONDONTWRITEBYTECODE": "1", **self.extra_env}
        for k, v in sorted(merged_env.items()):
            args.extend(["-e", f"{k}={v}"])
        args.extend([self.image, "sh", "-c", command_str])
        return args

    def __call__(self, command_str: str, worktree_dir: Path, timeout_sec: int = 120) -> tuple[int, str]:
        container_name = f"pc-verify-{uuid.uuid4().hex[:12]}"
        self.last_container_name = container_name
        args = self.build_docker_args(command_str, worktree_dir, container_name)
        self.commands_executed.append(list(args))
        try:
            proc = self._runner(
                args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return int(proc.returncode), out[-2000:]
        except subprocess.TimeoutExpired:
            self.cleanup_calls.append(container_name)
            try:
                self._runner(
                    [self.docker_bin, "rm", "-f", container_name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except Exception:
                pass
            return 124, f"Container verification command timed out after {timeout_sec}s: {command_str}"
        except FileNotFoundError:
            return 127, f"Docker binary '{self.docker_bin}' not found for container verification."


def _purge_python_bytecode(root: Path) -> None:
    """Remove pre-patch __pycache__/*.pyc so same-second equal-size edits never load stale bytecode."""
    for pycache in root.rglob("__pycache__"):
        if pycache.is_dir():
            shutil.rmtree(pycache, ignore_errors=True)
    for pyc in root.rglob("*.pyc"):
        try:
            pyc.unlink(missing_ok=True)
        except OSError:
            pass


def _run_shell_command(command: str, *, cwd: Path, timeout_sec: int = 120) -> tuple[int, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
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
    isolation_policy: str = "TRUSTED_LOCAL",
    container_runner: Any | None = None,
) -> dict[str, Any]:
    """Verify `export_res` on an isolated worktree checked out at `export_res.base_commit`.

    Supports explicit isolation modes (WAVE1_REVIEW §3 D6 / F39):
      - `TRUSTED_LOCAL`: clean detached Git worktree on local host (trusted developer / CI repos).
      - `CONTAINER`: requires an isolated container runner; fails closed BEFORE any local shell
        execution if no container runner is available (never silently falls back to host shell).
      - `DISABLED`: verification explicitly disabled; never certifies STRICT_TESTS.
    """
    ver_cfg = cmd.verification
    verify_cmd = (ver_cfg.verify_command or "").strip() if ver_cfg else ""
    regr_cmd = (ver_cfg.regression_command or "").strip() if ver_cfg else ""
    base_commit = export_res.base_commit
    norm_iso_policy = (isolation_policy or "TRUSTED_LOCAL").strip().upper()
    if norm_iso_policy == "CONTAINER" and container_runner is not None:
        container_img = getattr(container_runner, "image", "isolated-container")
        env_label = f"container:{container_img}/python-{sys.version_info.major}.{sys.version_info.minor}"
    else:
        env_label = f"python-{sys.version_info.major}.{sys.version_info.minor}/{platform.system()}"
    isolation_mode = (
        "docker_container"
        if norm_iso_policy == "CONTAINER"
        else ("disabled" if norm_iso_policy == "DISABLED" else "git_worktree_local")
    )

    def _base_report(**fields: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "base_commit": base_commit,
            "patch_sha256": export_res.sha256,
            "verify_command": verify_cmd,
            "regression_command": regr_cmd,
            "verifier_version": VERIFIER_VERSION,
            "environment": env_label,
            "isolation_mode": isolation_mode,
        }
        payload.update(fields)
        return payload

    if norm_iso_policy == "DISABLED":
        return _base_report(
            verified=False,
            baseline_reproduced=False,
            outcome_category="ENV_ERROR",
            repair_verdict="VERIFICATION_FAILED",
            error="Verification isolation policy is DISABLED; independent verification was not run.",
        )

    if norm_iso_policy == "CONTAINER" and container_runner is None:
        return _base_report(
            verified=False,
            baseline_reproduced=False,
            outcome_category="ENV_ERROR",
            repair_verdict="VERIFICATION_FAILED",
            error=(
                "CONTAINER verification isolation is required but no isolated container runner is available; "
                "refusing local host fallback (F39)."
            ),
        )

    if not verify_cmd:
        return _base_report(
            verified=False,
            baseline_reproduced=False,
            outcome_category="ENV_ERROR",
            repair_verdict="VERIFICATION_FAILED",
            error="No verify_command supplied for independent verification.",
        )

    ok_v, err_v = validate_verification_command(verify_cmd, field_name="verify_command")
    if not ok_v:
        return _base_report(
            verified=False,
            baseline_reproduced=False,
            outcome_category="COMMAND_REJECTED",
            repair_verdict="VERIFICATION_FAILED",
            error=err_v,
        )
    ok_r, err_r = validate_verification_command(regr_cmd, field_name="regression_command")
    if not ok_r:
        return _base_report(
            verified=False,
            baseline_reproduced=False,
            outcome_category="COMMAND_REJECTED",
            repair_verdict="VERIFICATION_FAILED",
            error=err_r,
        )

    repo = Path(repo_path).resolve()
    if not (repo / ".git").exists():
        return _base_report(
            verified=False,
            baseline_reproduced=False,
            outcome_category="ENV_ERROR",
            repair_verdict="VERIFICATION_FAILED",
            error=f"Repository path is not a git repo: {repo}",
        )

    with tempfile.TemporaryDirectory(prefix="pc_verify_wt_", ignore_cleanup_errors=True) as tmp_dir:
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
            return _base_report(
                verified=False,
                baseline_reproduced=False,
                outcome_category="ENV_ERROR",
                repair_verdict="VERIFICATION_FAILED",
                error=f"Failed creating verification worktree at {base_commit}: {wt_add.stderr.strip()}",
            )

        try:
            def _exec_check(command_str: str) -> tuple[int, str]:
                if norm_iso_policy == "CONTAINER" and callable(container_runner):
                    return container_runner(command_str, clean_wt, timeout_sec)
                return _run_shell_command(command_str, cwd=clean_wt, timeout_sec=timeout_sec)

            pre_rc, pre_out = _exec_check(verify_cmd)
            pre_env_err = _classify_run_env_error(pre_rc, pre_out)

            # 1. Empty diff path: check env errors, and ALWAYS run mandatory regression_command before ALREADY_RESOLVED (F26)
            if export_res.is_empty:
                if pre_env_err:
                    return _base_report(
                        verified=False,
                        already_resolved=False,
                        baseline_reproduced=False,
                        outcome_category="ENV_ERROR",
                        repair_verdict="VERIFICATION_FAILED",
                        pre_test_exit_code=pre_rc,
                        post_test_exit_code=pre_rc,
                        error=f"Baseline verification hit environment error ({pre_env_err}, rc={pre_rc}): {pre_out[:300]}",
                    )
                if pre_rc == 0:
                    regr_rc: int | None = None
                    regr_out = ""
                    if regr_cmd:
                        regr_rc, regr_out = _exec_check(regr_cmd)
                        regr_env_err = _classify_run_env_error(regr_rc, regr_out)
                        if regr_env_err:
                            return _base_report(
                                verified=False,
                                already_resolved=False,
                                baseline_reproduced=False,
                                outcome_category="ENV_ERROR",
                                repair_verdict="VERIFICATION_FAILED",
                                pre_test_exit_code=pre_rc,
                                post_test_exit_code=pre_rc,
                                regression_exit_code=regr_rc,
                                error=f"Baseline regression hit environment error ({regr_env_err}, rc={regr_rc}): {regr_out[:300]}",
                            )
                        if regr_rc != 0:
                            return _base_report(
                                verified=False,
                                already_resolved=False,
                                baseline_reproduced=False,
                                outcome_category="REGRESSION_FAILED",
                                repair_verdict="VERIFICATION_FAILED",
                                pre_test_exit_code=pre_rc,
                                post_test_exit_code=pre_rc,
                                regression_exit_code=regr_rc,
                                error=f"Empty diff passed target test but mandatory regression failed (rc={regr_rc}): {regr_out[:300]}",
                            )
                    return _base_report(
                        verified=True,
                        already_resolved=True,
                        baseline_reproduced=False,
                        outcome_category="ALREADY_RESOLVED",
                        repair_verdict="ALREADY_RESOLVED",
                        pre_test_exit_code=pre_rc,
                        post_test_exit_code=pre_rc,
                        regression_exit_code=regr_rc,
                        error="",
                    )
                return _base_report(
                    verified=False,
                    already_resolved=False,
                    baseline_reproduced=True,
                    outcome_category="NO_CHANGES",
                    repair_verdict="NO_CHANGES",
                    pre_test_exit_code=pre_rc,
                    post_test_exit_code=pre_rc,
                    error=f"Empty diff and baseline test still fails (rc={pre_rc}): {pre_out[:300]}",
                )

            # 2. Non-empty patch path: baseline MUST reproduce a genuine non-env failure (F25)
            if pre_env_err:
                return _base_report(
                    verified=False,
                    already_resolved=False,
                    baseline_reproduced=False,
                    outcome_category="ENV_ERROR",
                    repair_verdict="VERIFICATION_FAILED",
                    pre_test_exit_code=pre_rc,
                    error=f"Baseline target verification hit environment error ({pre_env_err}, rc={pre_rc}); defect reproduction inconclusive: {pre_out[:300]}",
                )
            if pre_rc == 0:
                return _base_report(
                    verified=False,
                    already_resolved=False,
                    baseline_reproduced=False,
                    outcome_category="BASELINE_ALREADY_PASSING",
                    repair_verdict="VERIFICATION_FAILED",
                    pre_test_exit_code=pre_rc,
                    error="Baseline target test already passed (rc=0) before applying patch; defect reproduction was not proven.",
                )

            apply_proc = subprocess.run(
                ["git", "apply", "--binary", "-"],
                input=export_res.patch_text.encode("utf-8"),
                cwd=str(clean_wt),
                capture_output=True,
                check=False,
            )
            if apply_proc.returncode != 0:
                apply_err = apply_proc.stderr.decode("utf-8", errors="replace").strip()
                return _base_report(
                    verified=False,
                    already_resolved=False,
                    baseline_reproduced=True,
                    outcome_category="APPLY_FAILED",
                    repair_verdict="VERIFICATION_FAILED",
                    pre_test_exit_code=pre_rc,
                    post_test_exit_code=apply_proc.returncode,
                    error=f"git apply failed on clean base_commit {base_commit}: {apply_err[:300]}",
                )

            _purge_python_bytecode(clean_wt)
            post_rc, post_out = _exec_check(verify_cmd)
            post_env_err = _classify_run_env_error(post_rc, post_out)
            if post_env_err:
                return _base_report(
                    verified=False,
                    already_resolved=False,
                    baseline_reproduced=True,
                    outcome_category="ENV_ERROR",
                    repair_verdict="VERIFICATION_FAILED",
                    pre_test_exit_code=pre_rc,
                    post_test_exit_code=post_rc,
                    error=f"Post-patch verification hit environment error ({post_env_err}, rc={post_rc}): {post_out[:300]}",
                )
            if post_rc != 0:
                return _base_report(
                    verified=False,
                    already_resolved=False,
                    baseline_reproduced=True,
                    outcome_category="TARGET_TEST_FAILED",
                    repair_verdict="VERIFICATION_FAILED",
                    pre_test_exit_code=pre_rc,
                    post_test_exit_code=post_rc,
                    error=f"Target verification failed (rc={post_rc}): {post_out[:300]}",
                )

            regr_rc = None
            regr_out = ""
            if regr_cmd:
                regr_rc, regr_out = _exec_check(regr_cmd)
                regr_env_err = _classify_run_env_error(regr_rc, regr_out)
                if regr_env_err:
                    return _base_report(
                        verified=False,
                        already_resolved=False,
                        baseline_reproduced=True,
                        outcome_category="ENV_ERROR",
                        repair_verdict="VERIFICATION_FAILED",
                        pre_test_exit_code=pre_rc,
                        post_test_exit_code=post_rc,
                        regression_exit_code=regr_rc,
                        error=f"Regression test suite hit environment error ({regr_env_err}, rc={regr_rc}): {regr_out[:300]}",
                    )
                if regr_rc != 0:
                    return _base_report(
                        verified=False,
                        already_resolved=False,
                        baseline_reproduced=True,
                        outcome_category="REGRESSION_FAILED",
                        repair_verdict="VERIFICATION_FAILED",
                        pre_test_exit_code=pre_rc,
                        post_test_exit_code=post_rc,
                        regression_exit_code=regr_rc,
                        error=f"Regression test suite failed (rc={regr_rc}): {regr_out[:300]}",
                    )

            return _base_report(
                verified=True,
                already_resolved=False,
                baseline_reproduced=True,
                outcome_category="VERIFIED_FIX",
                repair_verdict="VERIFIED",
                pre_test_exit_code=pre_rc,
                post_test_exit_code=post_rc,
                regression_exit_code=regr_rc,
                error="",
            )
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(clean_wt)],
                cwd=str(repo),
                capture_output=True,
                check=False,
            )
            subprocess.run(["git", "worktree", "prune"], cwd=str(repo), capture_output=True, check=False)
