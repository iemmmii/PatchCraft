from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from minisweagent.exceptions import Submitted

_PURE_SUBMIT_FIRST_LINE_RE = re.compile(r"^echo\s+['\"]?COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT['\"]?$")


def try_pure_submission_output(command: str) -> dict[str, Any] | None:
    """Safely materialize pure `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT[\\n<summary>]` commands.

    Under POSIX/Git Bash, a multiline LLM submission such as:
        echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
        Fixed race condition in OrderService
    would otherwise attempt to execute line 2 (`Fixed`) as a shell binary (exit 127), silently
    preventing submission. By intercepting ONLY commands whose first line is a strict standalone
    submission echo (zero shell chaining operators `;`, `&&`, `||`, `|`, `>`, `` ` ``, `$(`), we
    preserve identical cross-OS behavior on Linux Bash, macOS, and Windows while ensuring trailing
    summary lines are treated strictly as inert text rather than executable shell commands.
    """
    lines = command.strip().splitlines()
    if not lines or not _PURE_SUBMIT_FIRST_LINE_RE.match(lines[0].strip()):
        return None
    trailing = "\n".join(lines[1:])
    body = f"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n{trailing}" if trailing else "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"
    return {"output": body, "returncode": 0, "exception_info": ""}


def _resolve_bash_executable() -> str | None:
    """Locate bash on POSIX or Git Bash on Windows so multiline scripts & heredocs work reliably."""
    if found := shutil.which("bash"):
        # Avoid WSL stub on Windows unless no Git Bash exists
        if platform.system() != "Windows" or "system32" not in found.lower():
            return found
    if platform.system() == "Windows":
        candidates: list[Path] = []
        if git_path := shutil.which("git"):
            git_root = Path(git_path).resolve().parent.parent
            candidates.extend([git_root / "bin" / "bash.exe", git_root / "usr" / "bin" / "bash.exe"])
        candidates.extend(
            [
                Path(r"C:\Program Files\Git\bin\bash.exe"),
                Path(r"D:\Git\bin\bash.exe"),
                Path(r"D:\Git\usr\bin\bash.exe"),
            ]
        )
        for cand in candidates:
            if cand.is_file() and _bash_is_runnable(str(cand)):
                return str(cand)
    fallback = shutil.which("bash")
    return fallback if (fallback and _bash_is_runnable(fallback)) else None


def _bash_is_runnable(bash_exe: str) -> bool:
    try:
        probe = subprocess.run(
            [bash_exe, "-c", "exit 0"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return probe.returncode == 0
    except Exception:
        return False


class LocalWorkspaceConfig(BaseModel):
    cwd: str
    timeout: int = 30
    env: dict[str, str] = {}
    prefer_bash: bool = True


class LocalWorkspaceEnvironment:
    """Cross-platform (Windows Git Bash & Linux) isolated local directory environment."""

    def __init__(self, *, config_class: type = LocalWorkspaceConfig, **kwargs: Any) -> None:
        self.config: LocalWorkspaceConfig = config_class(**kwargs)
        self.logger = logging.getLogger("patchcraft.local_env")
        self._bash_exe: str | None = _resolve_bash_executable() if self.config.prefer_bash else None
        Path(self.config.cwd).mkdir(parents=True, exist_ok=True)

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return {**self.config.model_dump(), **platform.uname()._asdict(), **kwargs}

    def serialize(self) -> dict[str, Any]:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    "bash_executable": self._bash_exe,
                }
            }
        }

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = str(action.get("command", ""))
        work_dir = cwd or self.config.cwd
        run_env = {**os.environ, **self.config.env}

        pure_submit = try_pure_submission_output(command)
        if pure_submit is not None:
            self._check_finished(pure_submit)
            return pure_submit

        eff_timeout = timeout or self.config.timeout
        cmd_args: list[str] | str = [self._bash_exe, "-c", command] if self._bash_exe else command
        use_shell = self._bash_exe is None
        popen_kwargs: dict[str, Any] = {
            "cwd": work_dir,
            "env": run_env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "shell": use_shell,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(cmd_args, **popen_kwargs)
            raw_bytes, _ = proc.communicate(timeout=eff_timeout)
            text_out = (raw_bytes or b"").decode("utf-8", errors="replace")
            output = {"output": text_out, "returncode": proc.returncode or 0, "exception_info": ""}
        except subprocess.TimeoutExpired as exc:
            if proc is not None:
                self._terminate_process_tree(proc)
            raw_out = exc.output
            if isinstance(raw_out, bytes):
                raw_out = raw_out.decode("utf-8", errors="replace")
            output = {
                "output": (raw_out or "") + f"\n[TIMEOUT] Command exceeded {eff_timeout}s and process tree was terminated.",
                "returncode": -1,
                "exception_info": f"Command timed out after {eff_timeout}s",
            }
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                self._terminate_process_tree(proc)
            raw_out = getattr(exc, "output", None)
            if isinstance(raw_out, bytes):
                raw_out = raw_out.decode("utf-8", errors="replace")
            output = {
                "output": raw_out or "",
                "returncode": -1,
                "exception_info": f"Command execution failed: {exc}",
            }

        self._check_finished(output)
        return output

    @staticmethod
    def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
            else:
                import signal

                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass

    def _check_finished(self, output: dict[str, Any]) -> None:
        lines = str(output.get("output", "")).lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output.get("returncode") == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )
