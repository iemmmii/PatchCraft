from __future__ import annotations

import os
import time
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
        self._execution_epochs: dict[str, int] = {}
        self._worker_ids: dict[str, str] = {}
        self._claimed_last_seq_ids: dict[str, int] = {}

    def _headers_for_task(self, task_id: str) -> dict[str, str]:
        headers = dict(self._headers)
        epoch = self._execution_epochs.get(task_id)
        if epoch is not None:
            headers["X-Craft-Execution-Epoch"] = str(epoch)
        worker_id = self._worker_ids.get(task_id)
        if worker_id:
            headers["X-Craft-Worker-Id"] = worker_id
        return headers

    def claim_execution_lease(
        self,
        task_id: str,
        worker_id: str,
        *,
        command_id: str | None = None,
    ) -> int:
        """Atomically advance and acquire the monotonic execution fencing epoch on CraftRuntime."""
        url = f"{self.base_url}/internal/tasks/{task_id}/claim"
        params: dict[str, str] = {"workerId": worker_id}
        if command_id:
            params["commandId"] = command_id
        resp = self._session.post(
            url,
            params=params,
            headers=self._headers,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        epoch = int(data["executionEpoch"])
        self._execution_epochs[task_id] = epoch
        self._worker_ids[task_id] = worker_id
        self._claimed_last_seq_ids[task_id] = int(data.get("lastSeqId") or 0)
        return epoch

    def poll_pending_commands(self, *, limit: int = 1) -> list[dict[str, Any]]:
        """Poll pending TaskCommands from CraftRuntime standalone InMemoryCommandDispatcher."""
        url = f"{self.base_url}/internal/commands/poll"
        resp = self._session.get(
            url,
            params={"limit": max(1, int(limit))},
            headers=self._headers,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def push_event(self, task_id: str, event_json: str) -> dict[str, Any]:
        """Push a serialized AgentEvent directly to CraftRuntime /internal/events with fencing headers."""
        url = f"{self.base_url}/internal/events"
        resp = self._session.post(
            url,
            data=event_json.encode("utf-8"),
            headers=self._headers_for_task(task_id),
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def download_revision_patch(self, task_id: str, revision_id: str) -> tuple[str, str, str]:
        """Download exact immutable patch text, SHA-256, and base_commit for a pinned revision (F43)."""
        url = f"{self.base_url}/internal/tasks/{task_id}/revisions/{revision_id}/patch"
        resp = self._session.get(url, headers=self._headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        sha = str(resp.headers.get("X-Craft-Artifact-Sha256") or "")
        base = str(resp.headers.get("X-Craft-Base-Commit") or "")
        return resp.text, sha, base

    def start_verification_run(self, task_id: str, run_id: str, worker_id: str) -> dict[str, Any]:
        """Mark a pinned VerificationRun RUNNING before executing zero-LLM verification (F43)."""
        url = f"{self.base_url}/internal/tasks/{task_id}/verification-runs/{run_id}/start"
        headers = dict(self._headers)
        headers["X-Craft-Worker-Id"] = worker_id
        resp = self._session.post(url, headers=headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        return dict(resp.json())

    def submit_verification_run_report(
        self,
        task_id: str,
        run_id: str,
        content_text: str,
        *,
        verified: bool,
        base_commit: str | None = None,
        target_patch_sha256: str | None = None,
        worker_id: str = "verifier-worker",
    ) -> dict[str, Any]:
        """Submit verification report strictly bound to `run_id` via formal internal endpoint (F43/F45-F48)."""
        url = f"{self.base_url}/internal/tasks/{task_id}/verification-runs/{run_id}/report"
        headers = dict(self._headers)
        headers["X-Craft-Worker-Id"] = worker_id
        payload: dict[str, Any] = {
            "artifactType": "VERIFICATION_REPORT",
            "filename": "verification.json",
            "contentText": content_text,
            "verified": verified,
        }
        if base_commit:
            payload["baseCommit"] = base_commit
        if target_patch_sha256:
            payload["targetPatchSha256"] = target_patch_sha256
        resp = self._session.post(url, json=payload, headers=headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        return dict(resp.json())

    def fail_verification_run(
        self,
        task_id: str,
        run_id: str,
        *,
        worker_id: str = "verifier-worker",
        outcome_category: str = "ENV_ERROR",
        error_message: str = "Verification failed",
    ) -> dict[str, Any]:
        """Explicitly transition an unfinished VerificationRun to FAILED so it never hangs PENDING (F43)."""
        url = f"{self.base_url}/internal/tasks/{task_id}/verification-runs/{run_id}/fail"
        headers = dict(self._headers)
        headers["X-Craft-Worker-Id"] = worker_id
        resp = self._session.post(
            url,
            json={"outcomeCategory": outcome_category, "errorMessage": error_message},
            headers=headers,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def get_execution_epoch(self, task_id: str) -> int | None:
        return self._execution_epochs.get(task_id)

    def get_worker_id(self, task_id: str) -> str | None:
        return self._worker_ids.get(task_id)

    def get_claimed_last_seq_id(self, task_id: str) -> int:
        return self._claimed_last_seq_ids.get(task_id, 0)

    def save(self, state: CheckpointState) -> str:
        url = f"{self.base_url}/internal/tasks/{state.task_id}/checkpoints"
        resp = self._session.post(
            url,
            data=state.model_dump_json(),
            headers=self._headers_for_task(state.task_id),
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return state.checkpoint_id

    def upload_artifact(
        self,
        task_id: str,
        artifact_type: str,
        content_text: str,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        verified: bool = False,
        base_commit: str | None = None,
        target_patch_sha256: str | None = None,
        max_retries: int = 3,
        retry_backoff_s: float = 0.25,
    ) -> dict[str, Any]:
        """Upload durable task deliverable fenced by execution epoch, retrying transient 5xx/network errors."""
        url = f"{self.base_url}/internal/tasks/{task_id}/artifacts"
        payload: dict[str, Any] = {
            "artifactType": artifact_type,
            "contentText": content_text,
            "verified": verified,
        }
        if filename:
            payload["filename"] = filename
        if content_type:
            payload["contentType"] = content_type
        if base_commit:
            payload["baseCommit"] = base_commit
        if target_patch_sha256:
            payload["targetPatchSha256"] = target_patch_sha256

        attempts = max(1, int(max_retries))
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                resp = self._session.post(
                    url,
                    json=payload,
                    headers=self._headers_for_task(task_id),
                    timeout=self.timeout_sec,
                )
                if 400 <= resp.status_code < 500:
                    resp.raise_for_status()
                if resp.status_code >= 500:
                    resp.raise_for_status()
                return dict(resp.json())
            except requests.HTTPError as http_exc:
                status = getattr(http_exc.response, "status_code", 0) or 0
                if 400 <= status < 500:
                    raise
                last_exc = http_exc
            except Exception as exc:
                last_exc = exc
            if attempt < attempts:
                time.sleep(retry_backoff_s * attempt)
        assert last_exc is not None
        raise last_exc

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

    def is_task_cancelled(self, task_id: str) -> bool:
        """Poll CraftRuntime's internal status endpoint for cooperative cancellation (fail-open on blip)."""
        url = f"{self.base_url}/internal/tasks/{task_id}/status"
        try:
            resp = self._session.get(url, headers=self._headers, timeout=min(5, self.timeout_sec))
            if resp.status_code != 200:
                return False
            return bool(resp.json().get("cancel_requested", False))
        except Exception:
            return False

    def send_heartbeat(self, task_id: str) -> bool:
        """Refresh worker liveness heartbeat on CraftRuntime carrying fencing headers; return True if cancelled."""
        url = f"{self.base_url}/internal/tasks/{task_id}/heartbeat"
        try:
            resp = self._session.post(
                url,
                headers=self._headers_for_task(task_id),
                timeout=min(5, self.timeout_sec),
            )
            if resp.status_code != 200:
                return False
            return bool(resp.json().get("cancel_requested", False))
        except Exception:
            return False
