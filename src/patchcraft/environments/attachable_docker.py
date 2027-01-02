from __future__ import annotations

import logging
import subprocess
from typing import Any

from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
from minisweagent.exceptions import Submitted
from patchcraft.environments.local_workspace import try_pure_submission_output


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

    def export_patch(self, base_ref: str = "HEAD") -> str:
        """Export unified git diff directly from inside the attached/owned Docker container."""
        if not self.container_id:
            return ""
        work_dir = getattr(self.config, "cwd", "/workspace") or "/workspace"
        result = subprocess.run(
            [
                self.config.executable,
                "exec",
                "-w",
                work_dir,
                self.container_id,
                "git",
                "diff",
                base_ref,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        return result.stdout if result.returncode == 0 else ""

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
