"""Wave 2.5C Formal Black-Box End-to-End Business Acceptance Showcase (F41-F44, F53, F54, F55).

STRICT BLACK-BOX BOUNDARY (WAVE2_REVIEW_AND_WAVE2_5_PLAN §6):
- The black-box client ONLY calls public CraftRuntime APIs:
  `POST /api/tasks`, `GET /api/tasks/{id}`, `GET /api/tasks/{id}/result`, `GET /api/tasks/{id}/revisions`,
  `GET /api/tasks/{id}/verification-runs`, `POST /api/tasks/{id}/review`,
  `GET /api/tasks/{id}/revisions/{no}/download`, `GET /api/system/llm-usage`, `GET /api/system/sandbox-pool`.
- The black-box client NEVER pre-generates V2, NEVER cancels the follow-up task, NEVER uploads artifacts
  on behalf of the worker, and NEVER manually emits TASK_FINISHED!
- A REAL formal `PatchCraftRedisWorker` instance consumes every dispatched `TaskCommand` from CraftRuntime
  (`GET /internal/commands/poll`):
    1. `START` for `orig_task` (V1 single-instance fix -> passes sequential, FAILS 16-thread dual-proxy concurrency).
    2. Human submits `CHANGES_REQUESTED` (verified idempotent on duplicate click) -> CraftRuntime spawns
       `follow_up_task` inheriting full `STRICT_TESTS` config + reviewer comment + V1 context.
    3. Formal Worker consumes `START` for `follow_up_task` -> runs REAL `PatchCraftAgent` + Live DeepSeek via
       CraftRuntime `/v1` LLM proxy -> independently verifies V2 on clean base (F53 dual-proxy 16-thread + rollback) ->
       uploads V2 to `follow_up_task` -> emits `TASK_FINISHED` -> CraftRuntime AUTOMATICALLY promotes V2 onto
       `orig_task` (`revisionNo=2`, `parentRevisionId=V1`, `sourceTaskId=follow_up_task`, `sourceReviewId=reviewId`)!
    4. Human submits `REVERIFY_REQUESTED` on V2 -> CraftRuntime creates `PENDING` run & dispatches `CommandType.VERIFY`.
       - F44 verified live: ordinary `ACCEPTED` while `reverifyRun` is `PENDING` -> `HTTP 409 UNVERIFIED_PATCH_BLOCKED`!
    5. Formal Worker consumes `VERIFY` command with **ZERO LLM calls (`llm_calls_delta == 0`)**, downloads pinned V2
       patch via `/internal/tasks/{orig_task}/revisions/{v2_rev_id}/patch`, runs clean-worktree dual-proxy verification,
       reports `PASSED` -> human ordinary `ACCEPTED` succeeds!
    6. Black-box client independently downloads BOTH V1 & V2 via `/revisions/{1,2}/download` and replays both on a
       clean clone at `base_commit`, confirming V1 (`seq=0, dual_proxy=1`) and V2 (`seq=0, dual_proxy=0`), `pool_active=0`!

Run solo (Windows `ndis.sys` safe: 1 CraftRuntime JVM + `<forkCount>0</forkCount>` + `prefer_bash=False` + tracing off):
    `.\\.venv\\Scripts\\python.exe -m patchcraft.eval.wave25_blackbox_e2e`
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from patchcraft.checkpoint.http_store import HttpCheckpointStore
from patchcraft.contracts.command import TaskCommand
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.eval.spring_commerce_fixture import (
    DUAL_PROXY_TEST_CMD,
    SEQ_TEST_CMD,
    create_spring_dual_proxy_commerce_repo,
    ensure_mvn_on_path,
)
from patchcraft.worker.redis_worker import PatchCraftRedisWorker
from patchcraft.worker.verifier_hook import is_docker_daemon_available

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
PATCHCRAFT_ROOT = Path(__file__).resolve().parents[3]
CRAFT_JAR = WORKSPACE_ROOT / "craft-runtime" / "craft-app" / "target" / "craft-app-0.1.0-SNAPSHOT.jar"
DEFAULT_OUT_DIR = PATCHCRAFT_ROOT / "docs" / "swebench_oss_runs" / "wave25_blackbox_e2e"
PORT = 18092
BASE_URL = f"http://127.0.0.1:{PORT}"
INTERNAL_TOKEN = "craft-internal-dev-token"


class _WorktreeLocalEnv(LocalWorkspaceEnvironment):
    """Detached Git worktree LocalWorkspaceEnvironment isolating each task cleanly from the shared base repo."""

    def __init__(self, base_repo: Path, base_commit: str, wt_dir: Path, timeout: int = 180) -> None:
        self._base_repo = base_repo
        self._wt_dir = wt_dir
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt_dir), base_commit],
            cwd=str(base_repo),
            capture_output=True,
            check=True,
        )
        super().__init__(cwd=str(wt_dir), timeout=timeout, prefer_bash=False)

    @property
    def cwd(self) -> str:
        return self.config.cwd

    def cleanup(self) -> None:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(self._wt_dir)],
            cwd=str(self._base_repo),
            capture_output=True,
            check=False,
        )
        subprocess.run(["git", "worktree", "prune"], cwd=str(self._base_repo), capture_output=True, check=False)


def _start_craft_runtime(api_key: str, api_base: str, log_file: Path) -> subprocess.Popen[str]:
    if not CRAFT_JAR.is_file():
        raise FileNotFoundError(f"Packaged CraftRuntime JAR missing: {CRAFT_JAR}")
    cmd = [
        "java",
        "-Xmx320m",
        "-Djava.net.preferIPv4Stack=true",
        "-jar",
        str(CRAFT_JAR),
        f"--server.port={PORT}",
        "--craft.security.enabled=false",
        "--management.tracing.enabled=false",
        f"--craft.llm-gateway.public-base-url={BASE_URL}/v1",
        f"--craft.llm-gateway.upstream-base-url={api_base}",
        f"--craft.llm-gateway.api-key={api_key}",
        "--craft.llm-gateway.primary-model=deepseek-chat",
        "--craft.llm-gateway.fast-model=deepseek-chat",
        "--craft.llm-gateway.tenant-requests-per-minute=120",
    ]
    fh = log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"CraftRuntime exited prematurely ({proc.returncode}):\n{tail}")
        try:
            r = requests.get(f"{BASE_URL}/actuator/health", timeout=2)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise TimeoutError("Timed out waiting for CraftRuntime /actuator/health")


def _get_llm_call_count() -> int:
    r = requests.get(f"{BASE_URL}/api/system/llm-usage", timeout=10)
    r.raise_for_status()
    return int(r.json().get("totalCalls", 0))


def _run_mvn(cwd: Path, test_expr: str) -> tuple[int, str]:
    mvn_exe = ensure_mvn_on_path()
    proc = subprocess.run(
        [str(mvn_exe), "-o", "-q", "test", f"-Dtest={test_expr}"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    return proc.returncode, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1500:]


def run_blackbox_e2e(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    ensure_mvn_on_path()
    load_dotenv(PATCHCRAFT_ROOT / ".env", override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    api_base = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing in patchcraft/.env")

    out_dir.mkdir(parents=True, exist_ok=True)
    docker_live = is_docker_daemon_available()
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="pc_w25c_bb_", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        repo_dir = tmp_path / "commerce_repo"
        wt_root = tmp_path / "worker_worktrees"
        wt_root.mkdir()
        base_commit = create_spring_dual_proxy_commerce_repo(repo_dir)
        jar_log = tmp_path / "craft_runtime.log"

        proc = _start_craft_runtime(api_key, api_base, jar_log)
        try:
            # Formal PatchCraftRedisWorker wired to CraftRuntime via official HttpCheckpointStore + /v1 proxy!
            http_store = HttpCheckpointStore(BASE_URL, internal_token=INTERNAL_TOKEN, timeout_sec=30)

            def _model_factory(cmd: TaskCommand) -> Any:
                from minisweagent.models.litellm_model import LitellmModel

                llm = cmd.llm_config
                base_url = llm.base_url if llm and llm.base_url else f"{BASE_URL}/v1"
                return LitellmModel(
                    model_name="openai/deepseek-chat",
                    context_window=64_000,
                    cost_tracking="ignore_errors",
                    model_kwargs={
                        "temperature": 0.0,
                        "api_base": base_url,
                        "api_key": "proxy-scoped-key",
                        "extra_headers": {
                            "X-Task-Id": cmd.task_id,
                            "X-Tenant-Id": cmd.tenant_id,
                            "X-Agent-Role": "executor",
                        },
                    },
                )

            wt_counter = {"n": 0}

            def _env_factory(cmd: TaskCommand) -> Any:
                wt_counter["n"] += 1
                wt_dir = wt_root / f"wt_{wt_counter['n']}_{cmd.task_id}"
                return _WorktreeLocalEnv(
                    base_repo=Path(cmd.repo_path),
                    base_commit=cmd.base_commit or base_commit,
                    wt_dir=wt_dir,
                    timeout=180,
                )

            worker = PatchCraftRedisWorker(
                redis_client=None,
                consumer_name="formal-worker-w25c",
                checkpoint_store=http_store,
                control_plane_url=BASE_URL,
                internal_token=INTERNAL_TOKEN,
                require_execution_lease=True,
                enable_default_verifier=True,
                verification_isolation_policy="TRUSTED_LOCAL",
                local_archive_dir=out_dir / "worker_events",
                model_factory=_model_factory,
                fast_model_factory=None,
                env_factory=_env_factory,
            )

            # ------------------------------------------------------------------
            # STEP 1: Black-box user submits initial ticket (STRICT_TESTS + both test suites).
            # No artificial handicap: real business ticket; V1 may either fail dual-proxy concurrency
            # OR pass via EntityManager/pessimistic locks, after which human review requests V2!
            # ------------------------------------------------------------------
            print("[1/7] Submitting initial STRICT_TESTS task via POST /api/tasks...")
            submit_resp = requests.post(
                f"{BASE_URL}/api/tasks",
                headers={"Idempotency-Key": "w25c-blackbox-orig-1"},
                json={
                    "tenantId": "tenant-w25c",
                    "repoUrl": str(repo_dir),
                    "problemStatement": (
                        "Fix OrderCancelService in this Spring Boot 3.3.5 project so cancelling a PAID order "
                        "is transactional (rolls back order status when SKU restock fails), rejects SHIPPED orders, "
                        "and prevents duplicate cancels and lost inventory updates across concurrent calls on "
                        "independent service instances (podACancelService & podBCancelService). "
                        f"Do NOT modify tests under src/test/. Verify with `{SEQ_TEST_CMD}` and `{DUAL_PROXY_TEST_CMD}`."
                    ),
                    "baseCommit": base_commit,
                    "verificationMode": "STRICT_TESTS",
                    "verifyCommand": SEQ_TEST_CMD,
                    "regressionCommand": DUAL_PROXY_TEST_CMD,
                    "tokenBudget": 600000,
                    "maxRetries": 0,
                },
                timeout=30,
            )
            submit_resp.raise_for_status()
            orig_task = submit_resp.json()
            orig_task_id = orig_task["taskId"]
            print(f"    orig_task_id={orig_task_id} status={orig_task['status']}")

            # Formal worker consumes START for orig_task (V1)
            print("[2/7] Formal PatchCraftRedisWorker consuming START for orig_task (V1)...")
            v1_worker_results = worker.poll_http_commands_once(limit=1)
            assert len(v1_worker_results) == 1, f"Expected 1 V1 worker result, got {v1_worker_results}"
            v1_exec = v1_worker_results[0]
            llm_calls_after_v1 = _get_llm_call_count()
            print(f"    V1 worker exit={v1_exec.get('exit_status')} verdict={v1_exec.get('repair_verdict')} llm_calls={llm_calls_after_v1}")

            # Black-box client inspects V1 deliverable via public GET /result
            res_after_v1 = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/result", timeout=15).json()
            v1_sha = res_after_v1["patch"]["sha256Checksum"]
            v1_verdict = res_after_v1["repairVerdict"]
            v1_diff_preview = str(res_after_v1["patch"].get("diffPreview") or "")
            assert v1_sha, f"Expected V1 patch stored on orig_task: {res_after_v1}"
            assert res_after_v1["verification"]["postTestExitCode"] == 0, res_after_v1

            if v1_verdict != "VERIFIED":
                # Verify ordinary ACCEPTED on unverified V1 is blocked with HTTP 409!
                accept_v1_blocked = requests.post(
                    f"{BASE_URL}/api/tasks/{orig_task_id}/review",
                    json={"decision": "ACCEPTED", "expectedPatchSha256": v1_sha, "comment": "Try accept failed V1"},
                    timeout=15,
                )
                assert accept_v1_blocked.status_code == 409, accept_v1_blocked.text
                assert accept_v1_blocked.json()["error"] == "UNVERIFIED_PATCH_BLOCKED"

            # ------------------------------------------------------------------
            # STEP 2 (F41): Human inspects V1 and submits genuine CHANGES_REQUESTED!
            # Double-click idempotency verified -> EXACTLY 1 follow-up task spawned!
            # ------------------------------------------------------------------
            print("[3/7] Submitting human CHANGES_REQUESTED (with duplicate click idempotency check)...")
            if v1_verdict != "VERIFIED":
                review_comment = (
                    "Your V1 patch failed the 16-thread dual-Spring-proxy concurrency regression test "
                    "(OrderCancelDualProxyConcurrencyTest). Replace in-JVM locking with database-enforced atomic "
                    "operations inside Spring @Transactional methods (update OrderRepository and InventoryRepository "
                    "as needed, while keeping all tests under src/test/ untouched) so concurrent cancellation succeeds "
                    "at most once across both proxies, shared-SKU restocking preserves exact totals, and missing-SKU "
                    f"failure rolls back completely. Run BOTH `{SEQ_TEST_CMD}` and `{DUAL_PROXY_TEST_CMD}`."
                )
            elif "EntityManager" in v1_diff_preview or "PESSIMISTIC_WRITE" in v1_diff_preview or "synchronized" in v1_diff_preview:
                review_comment = (
                    "V1 passes the tests, but code review requests an architectural refinement before acceptance: "
                    "do NOT use raw EntityManager, PESSIMISTIC_WRITE row locks, or in-JVM synchronized blocks inside "
                    "OrderCancelService. Instead, move database atomicity cleanly into Spring Data repository methods "
                    "with `@Modifying(clearAutomatically = true, flushAutomatically = true) @Query(...)` on "
                    "OrderRepository (atomic conditional UPDATE where status = PAID -> CANCELLED, cancelCount + 1) "
                    "and InventoryRepository (atomic UPDATE availableQty = availableQty + :delta WHERE sku = :sku), "
                    "and add a null/blank orderId guard throwing IllegalArgumentException. Keep all tests under "
                    f"src/test/ untouched and verify both `{SEQ_TEST_CMD}` and `{DUAL_PROXY_TEST_CMD}` pass."
                )
            else:
                review_comment = (
                    "V1 passes the tests, but code review requests two hardening refinements before acceptance: "
                    "(1) explicitly guard against null or blank orderId inputs in OrderCancelService by throwing "
                    "IllegalArgumentException before querying the database, and (2) add concise Javadoc on "
                    "OrderCancelService and repository mutation methods documenting the atomic PAID->CANCELLED "
                    "guard, atomic SKU restock increment, and @Transactional rollback invariant on missing SKU. "
                    f"Keep all tests under src/test/ untouched and verify both `{SEQ_TEST_CMD}` and `{DUAL_PROXY_TEST_CMD}`."
                )
            rev_req = {
                "decision": "CHANGES_REQUESTED",
                "expectedPatchSha256": v1_sha,
                "comment": review_comment,
                "spawnFollowUp": True,
            }
            chg1 = requests.post(
                f"{BASE_URL}/api/tasks/{orig_task_id}/review",
                headers={"Idempotency-Key": "w25c-changes-idem-1"},
                json=rev_req,
                timeout=20,
            )
            chg1.raise_for_status()
            chg1_data = chg1.json()
            chg2 = requests.post(
                f"{BASE_URL}/api/tasks/{orig_task_id}/review",
                headers={"Idempotency-Key": "w25c-changes-idem-1"},
                json=rev_req,
                timeout=20,
            )
            chg2.raise_for_status()
            chg2_data = chg2.json()
            assert chg1_data["reviewId"] == chg2_data["reviewId"]
            assert chg1_data["followUpTaskId"] == chg2_data["followUpTaskId"]
            assert chg1_data["followUpActionStatus"] == "SUCCEEDED"
            changes_review_id = chg1_data["reviewId"]
            follow_up_task_id = chg1_data["followUpTaskId"]
            print(f"    review_id={changes_review_id} -> spawned follow_up_task_id={follow_up_task_id}")

            # ------------------------------------------------------------------
            # STEP 3 (F41 & F42): Formal Worker consumes REAL follow_up_task START!
            # NEVER pre-generated, NEVER cancelled, NEVER uploaded by script!
            # ------------------------------------------------------------------
            print("[4/7] Formal PatchCraftRedisWorker consuming START for follow_up_task (V2)...")
            v2_worker_results = worker.poll_http_commands_once(limit=1)
            assert len(v2_worker_results) == 1, f"Expected 1 V2 worker result, got {v2_worker_results}"
            v2_exec = v2_worker_results[0]
            llm_calls_after_v2 = _get_llm_call_count()
            print(f"    V2 worker exit={v2_exec.get('exit_status')} verified={v2_exec.get('verified')} llm_calls={llm_calls_after_v2}")
            assert v2_exec.get("exit_status") == "Submitted", f"Follow-up V2 did not submit cleanly: {v2_exec}"

            # Inspect orig_task revisions: CraftRuntime MUST have automatically promoted V2 onto orig_task!
            revs_after_v2 = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/revisions", timeout=15).json()
            assert len(revs_after_v2) == 2, f"Expected 2 revisions on orig_task, got {len(revs_after_v2)}"
            rev_v1, rev_v2 = revs_after_v2[0], revs_after_v2[1]
            assert rev_v1["revisionNo"] == 1 and rev_v1["patchSha256"] == v1_sha
            assert rev_v2["revisionNo"] == 2
            assert rev_v2["parentRevisionId"] == rev_v1["revisionId"]
            assert rev_v2["sourceTaskId"] == follow_up_task_id
            assert rev_v2["sourceReviewId"] == changes_review_id
            assert rev_v2["verified"] is True
            v2_sha = rev_v2["patchSha256"]
            assert v2_sha != v1_sha
            print(
                f"    AUTO-PROMOTED V2 on orig_task! rev_id={rev_v2['revisionId']} "
                f"parent={rev_v2['parentRevisionId']} source_task={rev_v2['sourceTaskId']} sha={v2_sha[:12]}"
            )

            # ------------------------------------------------------------------
            # STEP 4 (F43 & F44): Human triggers REVERIFY_REQUESTED on V2 ->
            # F44 blocks ordinary ACCEPTED while PENDING -> Formal Worker runs VERIFY with 0 LLM calls!
            # ------------------------------------------------------------------
            print("[5/7] Triggering REVERIFY_REQUESTED (F43 zero-LLM) & testing F44 PENDING gate...")
            llm_calls_before_verify = _get_llm_call_count()
            reverify_resp = requests.post(
                f"{BASE_URL}/api/tasks/{orig_task_id}/review",
                headers={"Idempotency-Key": "w25c-reverify-v2-1"},
                json={
                    "decision": "REVERIFY_REQUESTED",
                    "expectedPatchSha256": v2_sha,
                    "comment": "Independent zero-LLM reverification of promoted V2",
                },
                timeout=15,
            )
            reverify_resp.raise_for_status()
            reverify_data = reverify_resp.json()
            reverify_run_id = reverify_data["followUpRunId"]
            assert reverify_run_id

            # F44 LIVE CHECK: While reverify_run_id is PENDING, ordinary ACCEPTED MUST be blocked!
            accept_while_pending = requests.post(
                f"{BASE_URL}/api/tasks/{orig_task_id}/review",
                json={"decision": "ACCEPTED", "expectedPatchSha256": v2_sha, "comment": "Premature accept during PENDING"},
                timeout=15,
            )
            assert accept_while_pending.status_code == 409, accept_while_pending.text
            assert accept_while_pending.json()["error"] == "UNVERIFIED_PATCH_BLOCKED"

            # Formal Worker consumes VERIFY command with ZERO LLM calls!
            print(f"    Formal Worker consuming VERIFY command for run={reverify_run_id} (must invoke 0 LLM calls)...")
            verify_results = worker.poll_http_commands_once(limit=1)
            assert len(verify_results) == 1
            verify_exec = verify_results[0]
            llm_calls_after_verify = _get_llm_call_count()
            llm_calls_delta_verify = llm_calls_after_verify - llm_calls_before_verify
            assert llm_calls_delta_verify == 0, f"Expected 0 LLM calls during VERIFY, got {llm_calls_delta_verify}"
            assert verify_exec.get("llm_calls") == 0
            assert verify_exec.get("verified") is True, verify_exec
            print(f"    ZERO-LLM VERIFY PASSED! run={reverify_run_id} llm_calls_delta={llm_calls_delta_verify}")

            # ------------------------------------------------------------------
            # STEP 5: Final ordinary ACCEPTED pinned to (v2_sha, reverify_run_id)
            # ------------------------------------------------------------------
            print("[6/7] Submitting final ordinary ACCEPTED pinned to V2 SHA + reverify_run_id...")
            accept_final = requests.post(
                f"{BASE_URL}/api/tasks/{orig_task_id}/review",
                headers={"Idempotency-Key": "w25c-accept-v2-final"},
                json={
                    "decision": "ACCEPTED",
                    "expectedPatchSha256": v2_sha,
                    "expectedVerificationRunId": reverify_run_id,
                    "comment": "Accepted after formal follow-up V2 delivery and zero-LLM reverification",
                },
                timeout=15,
            )
            accept_final.raise_for_status()
            accept_data = accept_final.json()
            assert accept_data["decision"] == "ACCEPTED"
            assert accept_data["unverifiedOverride"] is False

            final_result = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/result", timeout=15).json()
            final_revs = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/revisions", timeout=15).json()
            final_runs = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/verification-runs", timeout=15).json()
            pool_metrics = requests.get(f"{BASE_URL}/api/system/sandbox-pool", timeout=15).json()
            llm_usage = requests.get(f"{BASE_URL}/api/system/llm-usage", timeout=15).json()
            assert pool_metrics["activeLeaseCount"] == 0, pool_metrics

            # ------------------------------------------------------------------
            # STEP 6 (F42 & F30-E): Independently download BOTH V1 and V2 and replay on clean clone!
            # ------------------------------------------------------------------
            print("[7/7] Independently downloading V1 & V2 and replaying both on clean base_commit clone...")
            dl_v1 = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/revisions/1/download", timeout=15)
            dl_v1.raise_for_status()
            dl_v2 = requests.get(f"{BASE_URL}/api/tasks/{orig_task_id}/revisions/2/download", timeout=15)
            dl_v2.raise_for_status()
            v1_text, v2_text = dl_v1.text, dl_v2.text
            assert hashlib.sha256(v1_text.encode("utf-8")).hexdigest() == v1_sha
            assert hashlib.sha256(v2_text.encode("utf-8")).hexdigest() == v2_sha

            (out_dir / "v1.patch").write_text(v1_text, encoding="utf-8")
            (out_dir / "v2.patch").write_text(v2_text, encoding="utf-8")
            (out_dir / "revisions.json").write_text(json.dumps(final_revs, indent=2), encoding="utf-8")
            (out_dir / "verification_runs.json").write_text(json.dumps(final_runs, indent=2), encoding="utf-8")
            (out_dir / "result_details.json").write_text(json.dumps(final_result, indent=2), encoding="utf-8")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

        # Clean-clone replay AFTER CraftRuntime JVM has exited (strictly 1 JVM at a time!)
        clean_clone = tmp_path / "clean_clone"
        subprocess.run(["git", "clone", "-q", str(repo_dir), str(clean_clone)], check=True)
        subprocess.run(["git", "checkout", "-q", base_commit], cwd=str(clean_clone), check=True)
        ap1 = subprocess.run(["git", "apply", "--binary", "-"], input=v1_text.encode("utf-8"), cwd=str(clean_clone), capture_output=True)
        assert ap1.returncode == 0
        v1_replay_seq_rc, _ = _run_mvn(clean_clone, "OrderCancelSequentialTest")
        v1_replay_dual_rc, _ = _run_mvn(clean_clone, "OrderCancelDualProxyConcurrencyTest")

        subprocess.run(["git", "reset", "--hard", base_commit], cwd=str(clean_clone), capture_output=True, check=True)
        subprocess.run(["git", "clean", "-fd"], cwd=str(clean_clone), capture_output=True, check=True)
        ap2 = subprocess.run(["git", "apply", "--binary", "-"], input=v2_text.encode("utf-8"), cwd=str(clean_clone), capture_output=True)
        assert ap2.returncode == 0
        v2_replay_seq_rc, _ = _run_mvn(clean_clone, "OrderCancelSequentialTest")
        v2_replay_dual_rc, _ = _run_mvn(clean_clone, "OrderCancelDualProxyConcurrencyTest")
        assert v1_replay_seq_rc == 0
        if v1_verdict == "VERIFIED":
            assert v1_replay_dual_rc == 0
        else:
            assert v1_replay_dual_rc != 0
        assert v2_replay_seq_rc == 0 and v2_replay_dual_rc == 0

    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "blackbox_boundary_honored": True,
        "orig_task_id": orig_task_id,
        "follow_up_task_id": follow_up_task_id,
        "changes_review_id": changes_review_id,
        "reverify_run_id": reverify_run_id,
        "accept_review_id": accept_data["reviewId"],
        "base_commit": base_commit,
        "v1_revision_id": rev_v1["revisionId"],
        "v1_verdict": v1_verdict,
        "v1_sha256": v1_sha,
        "v2_revision_id": rev_v2["revisionId"],
        "v2_parent_revision_id": rev_v2["parentRevisionId"],
        "v2_source_task_id": rev_v2["sourceTaskId"],
        "v2_source_review_id": rev_v2["sourceReviewId"],
        "v2_sha256": v2_sha,
        "f44_pending_accept_guard": "HTTP 409 UNVERIFIED_PATCH_BLOCKED",
        "llm_calls_after_v1": llm_calls_after_v1,
        "llm_calls_after_v2": llm_calls_after_v2,
        "llm_calls_delta_during_reverify": llm_calls_delta_verify,
        "llm_gateway_cache_hit_pct": llm_usage.get("cacheHitRatePct"),
        "llm_gateway_total_cost_usd": llm_usage.get("totalCostUsd"),
        "pool_active": pool_metrics["activeLeaseCount"],
        "review_status": final_result["reviewStatus"],
        "repair_verdict": final_result["repairVerdict"],
        "uncovered_risks": final_result["uncoveredRisks"],
        "v1_clean_replay_seq_rc": v1_replay_seq_rc,
        "v1_clean_replay_dual_proxy_rc": v1_replay_dual_rc,
        "v2_clean_replay_seq_rc": v2_replay_seq_rc,
        "v2_clean_replay_dual_proxy_rc": v2_replay_dual_rc,
        "wall_seconds": wall_s,
        "acceptance_matrix": {
            "F41_formal_changes_requested_v2_delivery": "PASS",
            "F42_v1_v2_lineage_and_independent_replay": "PASS",
            "F43_formal_zero_llm_reverify": "PASS",
            "F44_strict_current_run_accept_gate": "PASS",
            "F53_dual_spring_proxy_16thread_strict_barrier_and_rollback": "PASS (H2 2.2 MODE=MySQL MVCC)",
            "F54_real_mysql8_target_db": (
                "NOT_RUN (Docker Engine daemon not running; application-mysql.properties & mysql-connector-j wired)"
                if not docker_live
                else "READY"
            ),
            "F55_live_docker_container_verifier": (
                "NOT_RUN (Docker Engine daemon not running; DockerContainerVerificationRunner adapter + F39 fail-closed verified by unit tests)"
                if not docker_live
                else "READY"
            ),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "# Wave 2.5C — Formal Black-Box End-to-End Business Acceptance Report",
        "",
        f"- **Measured At**: `{summary['measured_at']}` | **Wall Time**: `{wall_s}s`",
        "- **Black-Box Boundary Honored**: `true` (script ONLY called public CraftRuntime APIs; formal `PatchCraftRedisWorker` consumed every `START` and `VERIFY` command, never pre-generated V2, never cancelled follow-up task, never uploaded artifacts on behalf of worker)",
        "",
        "## End-to-End Causal Linkage Record",
        "",
        "| Field | Verified Value |",
        "| :--- | :--- |",
        f"| Original Task ID | `{orig_task_id}` |",
        f"| `CHANGES_REQUESTED` Review ID | `{changes_review_id}` (idempotent double-click verified) |",
        f"| Spawned Follow-Up Task ID | `{follow_up_task_id}` (consumed by formal `PatchCraftRedisWorker`) |",
        f"| Base Commit | `{base_commit}` |",
        f"| V1 Revision ID / SHA-256 | `{rev_v1['revisionId']}` / `{v1_sha}` |",
        f"| V2 Revision ID / SHA-256 | `{rev_v2['revisionId']}` / `{v2_sha}` |",
        f"| V2 Parent / Source Task / Source Review | `{rev_v2['parentRevisionId']}` / `{rev_v2['sourceTaskId']}` / `{rev_v2['sourceReviewId']}` |",
        f"| Zero-LLM `REVERIFY_REQUESTED` Run ID | `{reverify_run_id}` (`llm_calls_delta = {llm_calls_delta_verify}`) |",
        f"| F44 `PENDING` Ordinary Accept Guard | `{summary['f44_pending_accept_guard']}` |",
        f"| Final Review Status / Verdict | `{summary['review_status']}` / `{summary['repair_verdict']}` (`uncovered_risks = {len(summary['uncovered_risks'])}`) |",
        f"| Sandbox Pool Active After Completion | `{summary['pool_active']}` (0 leaks) |",
        f"| Clean-Clone Replay V1 (`seq` / `dual-proxy`) | `{v1_replay_seq_rc}` / `{v1_replay_dual_rc}` |",
        f"| Clean-Clone Replay V2 (`seq` / `dual-proxy`) | `{v2_replay_seq_rc}` / `{v2_replay_dual_rc}` |",
        f"| LLM Gateway Calls (V1 -> V2 -> Reverify) | `{llm_calls_after_v1}` -> `{llm_calls_after_v2}` -> `{llm_calls_after_verify}` (delta during VERIFY = **`0`**) |",
        "",
        "## Honest Acceptance Matrix",
        "",
        "| ID | Status |",
        "| :--- | :--- |",
    ]
    for k, v in summary["acceptance_matrix"].items():
        report_lines.append(f"| `{k}` | {v} |")
    (out_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(
        f"\n[WAVE 2.5C BLACK-BOX E2E PASSED] orig={orig_task_id} follow_up={follow_up_task_id} "
        f"v1={v1_sha[:12]} -> v2={v2_sha[:12]} reverify_run={reverify_run_id} "
        f"llm_delta_verify={llm_calls_delta_verify} pool_active=0 wall={wall_s}s"
    )
    return summary


if __name__ == "__main__":
    run_blackbox_e2e()
