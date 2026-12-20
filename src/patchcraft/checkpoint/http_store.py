from __future__ import annotations

import os
from typing import Any

import requests

from patchcraft.contracts.checkpoint import CheckpointState


class HttpCheckpointStore:
    """Remote CheckpointStore backed by CraftRuntime's internal checkpoint REST API."""

    def __init__(
        self,
        base_url: str,
        *,
        auth_token: str | None = None,
        internal_token: str | None = None,
        timeout_sec: int = 15,
        session: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._session = session or requests.Session()
        self._headers: dict[str, str] = {"Content-Type": "application/json"}
        if auth_token:
            self._headers["Authorization"] = f"Bearer {auth_token}"
        effective_internal = internal_token if internal_token is not None else os.getenv("PATCHCRAFT_INTERNAL_TOKEN")
        if effective_internal:
            self._headers["X-Craft-Internal-Token"] = effective_internal

    def save(self, state: CheckpointState) -> str:
        url = f"{self.base_url}/internal/tasks/{state.task_id}/checkpoints"
        resp = self._session.post(
            url,
            data=state.model_dump_json(),
            headers=self._headers,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return state.checkpoint_id

    def load(self, task_id: str, checkpoint_id: str) -> CheckpointState:
        url = f"{self.base_url}/internal/tasks/{task_id}/checkpoints/{checkpoint_id}"
        resp = self._session.get(url, headers=self._headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        return CheckpointState.model_validate_json(resp.text)

    def load_latest(self, task_id: str) -> CheckpointState | None:
        url = f"{self.base_url}/internal/tasks/{task_id}/checkpoints/latest"
        resp = self._session.get(url, headers=self._headers, timeout=self.timeout_sec)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return CheckpointState.model_validate_json(resp.text)

    def list_checkpoints(self, task_id: str) -> list[str]:
        url = f"{self.base_url}/internal/tasks/{task_id}/checkpoints"
        resp = self._session.get(url, headers=self._headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        return list(data.get("checkpoint_ids", []))
