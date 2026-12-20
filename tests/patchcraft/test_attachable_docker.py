from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from patchcraft.environments import AttachableDockerEnvironment


def test_attached_container_skips_docker_run_and_never_destroys_on_cleanup() -> None:
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(stdout="hello from warm pool\n", returncode=0)

        env = AttachableDockerEnvironment(container_id="warm_pool_container_abc", cwd="/workspace")
        assert env.container_id == "warm_pool_container_abc"
        assert env.owns_container is False
        # Must NOT have called docker run during __init__
        assert mock_run.call_count == 0

        out = env.execute({"command": "echo hi"})
        assert out["returncode"] == 0
        assert "hello from warm pool" in out["output"]
        exec_cmd = mock_run.call_args_list[0].args[0]
        assert exec_cmd[:4] == ["docker", "exec", "-w", "/workspace"]
        assert "warm_pool_container_abc" in exec_cmd

        # Cleanup must NOT stop or remove externally owned container
        calls_before_cleanup = mock_run.call_count
        env.cleanup()
        assert mock_run.call_count == calls_before_cleanup

        serialized = env.serialize()
        assert serialized["info"]["config"]["attached_container_id"] == "warm_pool_container_abc"
        assert serialized["info"]["config"]["owns_container"] is False


def test_owned_container_starts_and_cleans_up_cross_platform() -> None:
    with patch("subprocess.run") as mock_run:
        mock_run.side_effect = [
            subprocess.CompletedProcess(args=["docker", "run"], returncode=0, stdout="owned_id_999\n", stderr=""),
            subprocess.CompletedProcess(args=["docker", "rm"], returncode=0, stdout="", stderr=""),
        ]

        env = AttachableDockerEnvironment(image="python:3.12", cwd="/workspace")
        assert env.container_id == "owned_id_999"
        assert env.owns_container is True
        assert mock_run.call_args_list[0].args[0][:2] == ["docker", "run"]

        env.cleanup()
        assert mock_run.call_count == 2
        assert mock_run.call_args_list[1].args[0] == ["docker", "rm", "-f", "owned_id_999"]

        # Calling cleanup twice must be idempotent
        env.cleanup()
        assert mock_run.call_count == 2


def test_requires_either_container_id_or_image() -> None:
    with pytest.raises(ValueError, match="Either 'container_id' or 'image'"):
        AttachableDockerEnvironment()
