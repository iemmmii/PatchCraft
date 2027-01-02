from __future__ import annotations

import hashlib
import logging
import shlex
import subprocess
from typing import Any

from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
from minisweagent.exceptions import Submitted
from patchcraft.environments.local_workspace import try_pure_submission_output
from patchcraft.environments.patch_export import PatchExportResult


class AttachableDockerConfig(DockerEnvironmentConfig):
    """DockerEnvironmentConfig extended to attach to an external Warm Pool container."""

    image: str = ""
    """Docker image to launch when container_id is not supplied."""
    container_id: str | None = None
    """Existing container ID allocated by craft-runtime Warm Pool. When set, skips docker run."""
    owns_container: bool | None = None
    """Whether this environment owns container lifecycle. Defaults to True if created locally, False if attached."""


class AttachableDockerEnvironment(DockerEnvironment):
    """Docker execution environment that supports both local creation and Warm Pool attachment."""

    def __init__(
        self,
        *,
        config_class: type = AttachableDockerConfig,
        logger: logging.Logger | None = None,
        **kwargs: Any,
    ) -> None:
        self.logger = logger or logging.getLogger("patchcraft.environment")
        self.container_id: str | None = None
        self.config: AttachableDockerConfig = config_class(**kwargs)
        self.owns_container: bool = (
            self.config.container_id is None
            if self.config.owns_container is None
            else self.config.owns_container
        )

        if self.config.container_id:
            self.container_id = self.config.container_id
            self.logger.info(
                "Attached to external container %s (owns_container=%s)",
                self.container_id,
                self.owns_container,
            )
        else:
            if not self.config.image:
                raise ValueError("Either 'container_id' or 'image' must be provided.")
            self._start_container()

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = str(action.get("command", ""))
        pure_submit = try_pure_submission_output(command)
        if pure_submit is not None:
            lines = pure_submit["output"].lstrip().splitlines(keepends=True)
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )
        return super().execute(action, cwd=cwd, timeout=timeout)

    def is_running(self) -> bool:
        """Check whether the attached or created container is currently running."""
        if not self.container_id:
            return False
        result = subprocess.run(
            [self.config.executable, "inspect", "-f", "{{.State.Running}}", self.container_id],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.returncode == 0 and result.stdout.strip().lower() == "true"

    def capture_base_commit(self, ref: str = "HEAD") -> str | None:
        """Resolve the exact base commit SHA inside the attached/owned Docker container."""
        if not self.container_id:
            return None
        work_dir = getattr(self.config, "cwd", "/workspace") or "/workspace"
        res = subprocess.run(
            [
                self.config.executable,
                "exec",
                "-w",
                work_dir,
                self.container_id,
                "git",
                "rev-parse",
                "--verify",
                f"{ref}^{{commit}}",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        sha = res.stdout.strip()
        return sha if res.returncode == 0 and sha else None

    def export_patch_result(self, base_ref: str = "HEAD", *, include_untracked: bool = True) -> PatchExportResult:
        """Export a complete diff (incl. untracked files, renames, binary, in-task commits) from inside Docker."""
        if not self.container_id:
            return PatchExportResult(ok=False, error="No container_id attached for Docker patch export.")
        work_dir = getattr(self.config, "cwd", "/workspace") or "/workspace"
        q_ref = shlex.quote(base_ref or "HEAD")
        add_flag = "-A" if include_untracked else "-u"
        shell_script = (
            "set -eu; "
            f"BASE=$(git rev-parse --verify {q_ref}'^{{commit}}'); "
            "TMPIDX=$(mktemp /tmp/pc_idx_XXXXXX); "
            "rm -f \"$TMPIDX\"; "
            "trap 'rm -f \"$TMPIDX\"' EXIT; "
            "export GIT_INDEX_FILE=\"$TMPIDX\"; "
            "git read-tree \"$BASE\"; "
            f"git add {add_flag} -- . "
            "':(exclude).patchcraft_*' ':(exclude)**/.patchcraft_*' "
            "':(exclude)__pycache__' ':(exclude)**/__pycache__/**' "
            "':(exclude).pytest_cache' ':(exclude)**/.pytest_cache/**' "
            "':(exclude)*.pyc' ':(exclude)**/*.pyc'; "
            "git diff --cached --binary -M \"$BASE\""
        )
        result = subprocess.run(
            [
                self.config.executable,
                "exec",
                "-w",
                work_dir,
                self.container_id,
                "sh",
                "-c",
                shell_script,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            return PatchExportResult(
                ok=False,
                base_commit=base_ref,
                error=f"Docker git patch export failed (rc={result.returncode}): {result.stderr.strip()[:300]}",
            )
        patch_text = result.stdout
        return PatchExportResult(
            ok=True,
            patch_text=patch_text,
            base_commit=base_ref,
            is_empty=not patch_text.strip(),
            has_binary=("GIT binary patch" in patch_text or "Binary files " in patch_text),
            sha256=hashlib.sha256(patch_text.encode("utf-8")).hexdigest(),
        )

    def export_patch(self, base_ref: str = "HEAD") -> str:
        """Export unified git diff directly from inside the attached/owned Docker container."""
        res = self.export_patch_result(base_ref=base_ref)
        return res.patch_text if res.ok else ""

    def serialize(self) -> dict[str, Any]:
        data = super().serialize()
        data["info"]["config"]["attached_container_id"] = self.container_id
        data["info"]["config"]["owns_container"] = self.owns_container
        return data

    def cleanup(self) -> None:
        """Cross-platform cleanup that never destroys externally owned Warm Pool containers."""
        if not getattr(self, "owns_container", False):
            return
        container_id = getattr(self, "container_id", None)
        if not container_id:
            return
        self.container_id = None
        try:
            subprocess.run(
                [self.config.executable, "rm", "-f", container_id],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except Exception:
            self.logger.warning("Failed to remove owned container %s during cleanup", container_id, exc_info=True)
