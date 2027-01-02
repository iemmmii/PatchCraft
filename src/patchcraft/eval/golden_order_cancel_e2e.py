"""Golden End-to-End Acceptance Showcase (PROJECT_REVIEW §6):
Order Duplicate-Cancel -> Double Inventory Restock (Java 17 + CraftRuntime V17 + PatchCraft + Live DeepSeek).

Exercises the complete production contract end-to-end with zero shortcuts:
  1. Boots real `craft-app-0.1.0-SNAPSHOT.jar` (Java 17 + Spring Boot 3.3.5 + Flyway V1–V17).
  2. Initializes a real 3-layer Java 17 Order/Inventory/Repository Git repo at immutable `base_commit`.
  3. Submits a `STRICT_TESTS` task with `Idempotency-Key`, `baseCommit`, `verifyCommand`, and `regressionCommand`
     (verifying duplicate submission idempotency).
  4. Claims execution epoch via `HttpCheckpointStore.claim_execution_lease()`, runs `PatchCraftAgent` with
     Tree-sitter Java `<repo_map>`, `FeedbackReplanAdvisor`, `SubmissionGuard`, and pre-finish deliverable hook:
       export_git_patch(base_commit) -> upload PATCH(verified=False) -> clean-worktree pre/post + 16-thread
       concurrency & rollback independent verification -> upload SHA-256-bound VERIFICATION_REPORT -> emit TASK_FINISHED.
  5. Confirms Java computes `repairVerdict=VERIFIED` and recycles sandbox (`pool_active=0`) strictly post-commit.
  6. Fetches unified `GET /api/tasks/{id}/result` (diff stats, pre/post/regression exit codes, 0 uncovered risks),
     submits version-pinned `POST /api/tasks/{id}/review` (`ACCEPTED`), downloads `changes.patch` AFTER sandbox
     destruction, and independently re-verifies on a brand-new clean clone of `base_commit`!
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "2")

import dotenv
import litellm
import requests

from minisweagent.models.litellm_model import LitellmModel
from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.checkpoint.http_store import HttpCheckpointStore
from patchcraft.contracts.command import CommandType, LimitsConfig, TaskCommand, VerificationConfig, VerificationMode
from patchcraft.contracts.events import AgentEvent
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.patch_export import capture_base_commit, export_git_patch
from patchcraft.guards.submission import SubmissionGuardConfig
from patchcraft.worker.verifier_hook import run_default_patch_verification

ORDER_JAVA = """\
package com.commerce.model;

public class Order {
    public enum Status { CREATED, PAID, CANCELLED }

    private final String orderId;
    private final String sku;
    private final int quantity;
    private volatile Status status;
    private int cancelCount;

    public Order(String orderId, String sku, int quantity, Status initialStatus) {
        this.orderId = orderId;
        this.sku = sku;
        this.quantity = quantity;
        this.status = initialStatus;
        this.cancelCount = 0;
    }

    public String getOrderId() { return orderId; }
    public String getSku() { return sku; }
    public int getQuantity() { return quantity; }
    public Status getStatus() { return status; }
    public void setStatus(Status status) { this.status = status; }
    public int getCancelCount() { return cancelCount; }
    public void incrementCancelCount() { this.cancelCount++; }
}
"""

ORDER_REPO_JAVA = """\
package com.commerce.repo;

import com.commerce.model.Order;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public class OrderRepository {
    private final Map<String, Order> store = new ConcurrentHashMap<>();

    public void save(Order order) {
        store.put(order.getOrderId(), order);
    }

    public Order findById(String orderId) {
        return store.get(orderId);
    }
}
"""

INVENTORY_SERVICE_JAVA = """\
package com.commerce.service;

import java.util.HashMap;
import java.util.Map;

public class InventoryService {
    private final Map<String, Integer> stock = new HashMap<>();

    public void setStock(String sku, int qty) {
        stock.put(sku, qty);
    }

    public int getStock(String sku) {
        Integer v = stock.get(sku);
        if (v == null) {
            throw new IllegalArgumentException("Unknown SKU: " + sku);
        }
        return v;
    }

    public void restock(String sku, int delta) {
        if (delta <= 0) {
            throw new IllegalArgumentException("delta must be positive");
        }
        Integer cur = stock.get(sku);
        if (cur == null) {
            throw new IllegalArgumentException("Unknown SKU: " + sku);
        }
        // Artificial micro-delay exposes non-atomic read-modify-write under concurrent restocks
        Thread.yield();
        stock.put(sku, cur + delta);
    }
}
"""

ORDER_CANCEL_SERVICE_JAVA = """\
package com.commerce.service;

import com.commerce.model.Order;
import com.commerce.repo.OrderRepository;

/**
 * Coordinates order cancellation and inventory restocking.
 * BUGS:
 * 1. Non-atomic check-then-act allows concurrent cancelOrder() calls to both pass the status check
 *    and restock inventory multiple times!
 * 2. Even on sequential calls, status is mutated BEFORE inventoryService.restock(), so if restock()
 *    throws (e.g. invalid SKU), the order is left permanently CANCELLED instead of rolling back!
 */
public class OrderCancelService {
    private final OrderRepository orderRepo;
    private final InventoryService inventoryService;

    public OrderCancelService(OrderRepository orderRepo, InventoryService inventoryService) {
        this.orderRepo = orderRepo;
        this.inventoryService = inventoryService;
    }

    public boolean cancelOrder(String orderId) {
        Order order = orderRepo.findById(orderId);
        if (order == null) {
            throw new IllegalArgumentException("Order not found: " + orderId);
        }
        if (order.getStatus() == Order.Status.CANCELLED) {
            return false;
        }
        // Simulates small persistence/audit latency between check and status update
        Thread.yield();
        order.setStatus(Order.Status.CANCELLED);
        order.incrementCancelCount();
        inventoryService.restock(order.getSku(), order.getQuantity());
        orderRepo.save(order);
        return true;
    }
}
"""

SEQ_TEST_JAVA = """\
import com.commerce.model.Order;
import com.commerce.repo.OrderRepository;
import com.commerce.service.InventoryService;
import com.commerce.service.OrderCancelService;

public class OrderCancelSequentialTest {
    public static void main(String[] args) {
        OrderRepository repo = new OrderRepository();
        InventoryService inv = new InventoryService();
        OrderCancelService svc = new OrderCancelService(repo, inv);

        // 1. Sequential duplicate cancel must restock exactly once
        inv.setStock("SKU-1", 10);
        repo.save(new Order("ORD-1", "SKU-1", 3, Order.Status.PAID));
        if (!svc.cancelOrder("ORD-1")) throw new AssertionError("First cancel must return true");
        if (svc.cancelOrder("ORD-1")) throw new AssertionError("Duplicate cancel must return false");
        if (inv.getStock("SKU-1") != 13) {
            throw new AssertionError("Expected stock 13 after duplicate cancel, got " + inv.getStock("SKU-1"));
        }

        // 2. Rollback consistency: if restock fails (unknown SKU), order MUST stay PAID (not CANCELLED)!
        repo.save(new Order("ORD-BAD", "SKU-MISSING", 2, Order.Status.PAID));
        boolean threw = false;
        try {
            svc.cancelOrder("ORD-BAD");
        } catch (IllegalArgumentException expected) {
            threw = true;
        }
        if (!threw) throw new AssertionError("Expected IllegalArgumentException for unknown SKU");
        Order badOrder = repo.findById("ORD-BAD");
        if (badOrder.getStatus() != Order.Status.PAID) {
            throw new AssertionError("Rollback failed: order status became " + badOrder.getStatus() + " after restock exception!");
        }
        System.out.println("SEQUENTIAL_AND_ROLLBACK_PASS");
    }
}
"""

CONC_TEST_JAVA = """\
import com.commerce.model.Order;
import com.commerce.repo.OrderRepository;
import com.commerce.service.InventoryService;
import com.commerce.service.OrderCancelService;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

public class OrderCancelConcurrencyTest {
    public static void main(String[] args) throws Exception {
        for (int round = 0; round < 12; round++) {
            OrderRepository repo = new OrderRepository();
            InventoryService inv = new InventoryService();
            OrderCancelService svc = new OrderCancelService(repo, inv);

            String oid = "ORD-RACE-" + round;
            inv.setStock("SKU-RACE", 100);
            repo.save(new Order(oid, "SKU-RACE", 5, Order.Status.PAID));

            int threads = 16;
            CyclicBarrier barrier = new CyclicBarrier(threads);
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            AtomicInteger winners = new AtomicInteger(0);
            List<Future<?>> futures = new ArrayList<>();
            for (int t = 0; t < threads; t++) {
                futures.add(pool.submit(() -> {
                    try {
                        barrier.await();
                        if (svc.cancelOrder(oid)) {
                            winners.incrementAndGet();
                        }
                    } catch (Exception e) {
                        throw new RuntimeException(e);
                    }
                }));
            }
            for (Future<?> f : futures) {
                f.get();
            }
            pool.shutdownNow();

            if (winners.get() != 1) {
                throw new AssertionError("Round " + round + ": expected exactly 1 winning cancel, got " + winners.get());
            }
            if (inv.getStock("SKU-RACE") != 105) {
                throw new AssertionError("Round " + round + ": double restock detected! stock=" + inv.getStock("SKU-RACE"));
            }
            if (repo.findById(oid).getCancelCount() != 1) {
                throw new AssertionError("Round " + round + ": cancelCount=" + repo.findById(oid).getCancelCount());
            }
        }
        System.out.println("CONCURRENCY_16_THREADS_12_ROUNDS_PASS");
    }
}
"""


class _HttpEventSink:
    """Streams AgentEvent directly to CraftRuntime `/internal/events` carrying fencing headers."""

    def __init__(self, base_url: str, *, epoch: int, worker_id: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.epoch = epoch
        self.worker_id = worker_id
        self.events: list[AgentEvent] = []

    def emit(self, event: AgentEvent) -> None:
        self.events.append(event)
        resp = requests.post(
            f"{self.base_url}/internal/events",
            data=event.model_dump_json(),
            headers={
                "Content-Type": "application/json",
                "X-Craft-Execution-Epoch": str(self.epoch),
                "X-Craft-Worker-Id": self.worker_id,
            },
            timeout=15,
        )
        resp.raise_for_status()

    def flush(self) -> None:
        return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/actuator/health", timeout=2)
            if r.status_code == 200 and r.json().get("status") == "UP":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"CraftRuntime did not become healthy at {base_url} within {timeout_s}s")


def _init_java_order_repo(repo: Path) -> str:
    (repo / "src" / "com" / "commerce" / "model").mkdir(parents=True)
    (repo / "src" / "com" / "commerce" / "repo").mkdir(parents=True)
    (repo / "src" / "com" / "commerce" / "service").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "com" / "commerce" / "model" / "Order.java").write_text(ORDER_JAVA, encoding="utf-8")
    (repo / "src" / "com" / "commerce" / "repo" / "OrderRepository.java").write_text(ORDER_REPO_JAVA, encoding="utf-8")
    (repo / "src" / "com" / "commerce" / "service" / "InventoryService.java").write_text(INVENTORY_SERVICE_JAVA, encoding="utf-8")
    (repo / "src" / "com" / "commerce" / "service" / "OrderCancelService.java").write_text(ORDER_CANCEL_SERVICE_JAVA, encoding="utf-8")
    (repo / "tests" / "OrderCancelSequentialTest.java").write_text(SEQ_TEST_JAVA, encoding="utf-8")
    (repo / "tests" / "OrderCancelConcurrencyTest.java").write_text(CONC_TEST_JAVA, encoding="utf-8")

    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "golden@patchcraft.dev"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Golden Demo"], cwd=str(repo), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "initial order-inventory service with duplicate cancel & rollback bugs"], cwd=str(repo), check=True, capture_output=True)
    sha = capture_base_commit(repo)
    assert sha is not None
    return sha


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[3]
    workspace_root = pkg_root.parent
    jar_path = workspace_root / "craft-runtime" / "craft-app" / "target" / "craft-app-0.1.0-SNAPSHOT.jar"
    if not jar_path.is_file():
        raise SystemExit(f"CraftRuntime JAR not found: {jar_path}. Run mvn package first.")
    if shutil.which("javac") is None or shutil.which("java") is None:
        raise SystemExit("JDK 17 javac/java required on PATH.")

    env_file = pkg_root / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY required in patchcraft/.env")
    litellm.suppress_debug_info = True

    out_dir = pkg_root / "docs" / "swebench_oss_runs" / "golden_order_cancel_e2e"
    out_dir.mkdir(parents=True, exist_ok=True)

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    started_all = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="pc_golden_order_", ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        repo_dir = tmp / "order_inventory_repo"
        base_commit = _init_java_order_repo(repo_dir)

        log_file = tmp / "craft_runtime.log"
        log_fh = log_file.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                "java",
                "-jar",
                str(jar_path),
                f"--server.port={port}",
                "--craft.security.enabled=false",
                f"--craft.llm-gateway.api-key={api_key}",
            ],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(workspace_root / "craft-runtime"),
        )
        try:
            _wait_health(base_url)

            seq_verify_cmd = (
                'javac -d out_verify src/com/commerce/model/*.java src/com/commerce/repo/*.java '
                'src/com/commerce/service/*.java tests/OrderCancelSequentialTest.java '
                '&& java -cp out_verify OrderCancelSequentialTest'
            )
            conc_regr_cmd = (
                'javac -d out_verify src/com/commerce/model/*.java src/com/commerce/repo/*.java '
                'src/com/commerce/service/*.java tests/OrderCancelConcurrencyTest.java '
                '&& java -cp out_verify OrderCancelConcurrencyTest'
            )

            problem_statement = (
                "In this Java 17 order/inventory project (`src/com/commerce/...`), duplicate/concurrent order "
                "cancellation causes two critical production bugs:\n"
                "1. **Concurrent double-restock race**: When multiple threads call `OrderCancelService.cancelOrder(orderId)` "
                "concurrently, non-atomic check-then-act allows more than one thread to restock inventory, and "
                "`InventoryService.restock()` is not thread-safe.\n"
                "2. **Missing rollback consistency**: If `inventoryService.restock(...)` throws (e.g. unknown SKU), "
                "the order status was already mutated to `CANCELLED` instead of remaining in its prior state (`PAID`).\n"
                "Fix the root cause cleanly under `src/com/commerce/` WITHOUT modifying any files under `tests/`. "
                "Verify by compiling and running BOTH `tests/OrderCancelSequentialTest.java` and "
                "`tests/OrderCancelConcurrencyTest.java`, then submit with standalone:\n"
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            )

            # 1. Submit STRICT_TESTS task with Idempotency-Key & immutable baseCommit (confirm duplicate returns same taskId)
            idem_key = f"golden-order-{base_commit[:8]}"
            sub_payload = {
                "tenantId": "golden-commerce",
                "repoUrl": str(repo_dir),
                "problemStatement": problem_statement,
                "tokenBudget": 80000,
                "baseCommit": base_commit,
                "verificationMode": "STRICT_TESTS",
                "verifyCommand": seq_verify_cmd,
                "regressionCommand": conc_regr_cmd,
                "tags": ["golden-demo", "java17", "concurrency"],
            }
            r1 = requests.post(f"{base_url}/api/tasks", headers={"Idempotency-Key": idem_key}, json=sub_payload, timeout=15)
            r1.raise_for_status()
            r2 = requests.post(f"{base_url}/api/tasks", headers={"Idempotency-Key": idem_key}, json=sub_payload, timeout=15)
            r2.raise_for_status()
            assert r1.json()["taskId"] == r2.json()["taskId"], "Idempotency-Key deduplication failed!"
            task_id = r1.json()["taskId"]

            # 2. Claim execution epoch on CraftRuntime
            worker_id = "golden-worker-1"
            ckpt_store = HttpCheckpointStore(base_url)
            epoch = ckpt_store.claim_execution_lease(task_id, worker_id)
            last_seq = ckpt_store.get_claimed_last_seq_id(task_id)
            sink = _HttpEventSink(base_url, epoch=epoch, worker_id=worker_id)

            cmd = TaskCommand(
                command_type=CommandType.START,
                task_id=task_id,
                tenant_id="golden-commerce",
                repo_path=str(repo_dir),
                base_commit=base_commit,
                verification=VerificationConfig(
                    mode=VerificationMode.STRICT_TESTS,
                    verify_command=seq_verify_cmd,
                    regression_command=conc_regr_cmd,
                ),
                problem_statement=problem_statement,
                limits=LimitsConfig(max_steps=14, max_cost_usd=0.25),
            )

            ver_report_holder: dict[str, Any] = {}
            patch_export_holder: dict[str, Any] = {}

            def _pre_finalize(extra: dict[str, Any]) -> dict[str, Any]:
                exp = export_git_patch(repo_dir, base_ref=base_commit, include_untracked=True)
                patch_export_holder["export"] = exp
                if not exp.ok or exp.is_empty:
                    return {
                        "ok": False,
                        "exit_status": "PatchExportFailed" if not exp.ok else "NoChanges",
                        "reason": exp.error or "empty_diff",
                        "repair_verdict": "ARTIFACT_FAILED" if not exp.ok else "NO_CHANGES",
                        "verified": False,
                    }
                # Upload raw PATCH (verified=False) BEFORE independent verification
                patch_meta = ckpt_store.upload_artifact(
                    task_id,
                    "PATCH",
                    exp.patch_text,
                    filename="changes.patch",
                    verified=False,
                    base_commit=base_commit,
                )
                assert patch_meta["verified"] is False
                patch_sha = patch_meta["sha256Checksum"]

                # Clean-worktree independent verification (pre-fail -> git apply -> post-seq PASS -> 16-thread conc PASS)
                ver = run_default_patch_verification(cmd, exp, repo_dir, timeout_sec=60)
                ver["patch_sha256"] = patch_sha
                ver_report_holder["report"] = ver

                ckpt_store.upload_artifact(
                    task_id,
                    "VERIFICATION_REPORT",
                    json.dumps(ver, indent=2),
                    filename="verification.json",
                    verified=bool(ver["verified"]),
                    base_commit=base_commit,
                    target_patch_sha256=patch_sha,
                )
                if not ver["verified"]:
                    return {
                        "ok": False,
                        "exit_status": "VerificationFailed",
                        "reason": "independent_verification_failed",
                        "repair_verdict": "VERIFICATION_FAILED",
                        "error": ver.get("error", ""),
                        "artifact_sha256": patch_sha,
                        "base_commit": base_commit,
                        "verified": False,
                    }
                ckpt_store.upload_artifact(
                    task_id,
                    "SUMMARY",
                    f"# Golden Order-Cancel Fix — `{task_id}`\n- Base: `{base_commit}`\n- Patch SHA-256: `{patch_sha}`\n- Verified: `True`\n",
                    filename="summary.md",
                    verified=True,
                    base_commit=base_commit,
                )
                return {
                    "ok": True,
                    "artifact_sha256": patch_sha,
                    "base_commit": base_commit,
                    "verified": True,
                    "repair_verdict": "VERIFIED",
                }

            model = LitellmModel(
                model_name="deepseek/deepseek-chat",
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={
                    "api_key": api_key,
                    "api_base": f"{base_url}/v1",
                    "temperature": 0.0,
                    "timeout": 45,
                    "extra_headers": {
                        "X-Task-Id": task_id,
                        "X-Tenant-Id": "golden-commerce",
                        "X-Agent-Role": "executor",
                    },
                },
            )
            env = LocalWorkspaceEnvironment(cwd=str(repo_dir), timeout=45)
            agent = PatchCraftAgent(
                model=model,
                env=env,
                event_sink=sink,
                checkpoint_store=ckpt_store,
                pre_finalize_hook=_pre_finalize,
                execution_epoch=epoch,
                worker_id=worker_id,
                initial_seq_id=last_seq,
                base_commit=base_commit,
                task_id=task_id,
                step_limit=14,
                cost_limit=0.25,
                enable_repo_map=True,
                repo_root_for_map=str(repo_dir),
                workspace_root_for_editor=str(repo_dir),
                enable_edit_semantic_lint=True,
                submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True),
                system_template=(
                    "You are PatchCraft inside the Java 17 repository root. "
                    "Inspect the classes, reproduce the failures, apply a clean minimal fix under `src/com/commerce/` "
                    "WITHOUT editing `tests/`, compile & run BOTH `OrderCancelSequentialTest` and "
                    "`OrderCancelConcurrencyTest`, and submit with standalone:\n"
                    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                ),
                instance_template="{{ task }}",
                context={"context_class": "patchcraft.context.hierarchical.HierarchicalContextManager", "threshold": 0.65, "keep_recent_turns": 4},
            )

            run_res = agent.run(problem_statement)
            assert run_res.get("exit_status") == "Submitted", f"Golden run did not submit cleanly: {run_res}"
            assert run_res.get("verified") is True, f"Golden run did not verify: {ver_report_holder}"

            # 3. Verify Java Control Plane state, post-commit sandbox recycle, & unified GET /result
            pool_after = requests.get(f"{base_url}/api/system/sandbox-pool", timeout=5).json()
            assert pool_after["activeLeaseCount"] == 0, f"Sandbox leaked: {pool_after}"

            details = requests.get(f"{base_url}/api/tasks/{task_id}/result", timeout=10).json()
            assert details["status"] == "COMPLETED"
            assert details["repairVerdict"] == "VERIFIED"
            assert details["baseCommit"] == base_commit
            assert details["patch"]["verified"] is True
            assert details["verification"]["preTestExitCode"] != 0
            assert details["verification"]["postTestExitCode"] == 0
            assert details["verification"]["regressionExitCode"] == 0
            assert details["uncoveredRisks"] == [], f"Unexpected uncovered risks: {details['uncoveredRisks']}"
            patch_sha = details["patch"]["sha256Checksum"]

            # 4. Human Review Workflow (V17): stale SHA rejected 409 -> exact SHA ACCEPTED 201!
            stale_rev = requests.post(
                f"{base_url}/api/tasks/{task_id}/review",
                json={"decision": "ACCEPTED", "expectedPatchSha256": "0000stale"},
                timeout=10,
            )
            assert stale_rev.status_code == 409 and stale_rev.json()["error"] == "PATCH_VERSION_MISMATCH"

            acc_rev = requests.post(
                f"{base_url}/api/tasks/{task_id}/review",
                headers={"Idempotency-Key": "golden-accept-1"},
                json={
                    "decision": "ACCEPTED",
                    "expectedPatchSha256": patch_sha,
                    "comment": "Verified atomic cancel + rollback + 16-thread concurrency pass.",
                },
                timeout=10,
            )
            acc_rev.raise_for_status()
            assert acc_rev.json()["decision"] == "ACCEPTED"

            details_after = requests.get(f"{base_url}/api/tasks/{task_id}/result", timeout=10).json()
            assert details_after["reviewStatus"] == "ACCEPTED"

            # 5. Download changes.patch AFTER sandbox destroyed & independently replay on brand-new clean clone of base_commit!
            dl = requests.get(f"{base_url}/api/tasks/{task_id}/artifacts/PATCH/download", timeout=10)
            dl.raise_for_status()
            assert dl.headers.get("X-Craft-Artifact-Sha256") == patch_sha
            assert hashlib.sha256(dl.content).hexdigest() == patch_sha

            clean_replay = tmp / "clean_replay"
            subprocess.run(["git", "worktree", "add", "--detach", str(clean_replay), base_commit], cwd=str(repo_dir), check=True, capture_output=True)
            pre_chk = subprocess.run(seq_verify_cmd, cwd=str(clean_replay), shell=True, capture_output=True, text=True)
            assert pre_chk.returncode != 0, "Base commit should fail before patch!"
            subprocess.run(["git", "apply", "--binary", "-"], input=dl.content, cwd=str(clean_replay), check=True, capture_output=True)
            post_seq = subprocess.run(seq_verify_cmd, cwd=str(clean_replay), shell=True, capture_output=True, text=True)
            assert post_seq.returncode == 0 and "SEQUENTIAL_AND_ROLLBACK_PASS" in post_seq.stdout, post_seq.stdout + post_seq.stderr
            post_conc = subprocess.run(conc_regr_cmd, cwd=str(clean_replay), shell=True, capture_output=True, text=True)
            assert post_conc.returncode == 0 and "CONCURRENCY_16_THREADS_12_ROUNDS_PASS" in post_conc.stdout, post_conc.stdout + post_conc.stderr

            # Archive reproducible evidence bundle!
            wall_s = round(time.perf_counter() - started_all, 2)
            fb_events = [
                e.payload for e in sink.events
                if e.event_type.value == "METRIC_UPDATE" and e.payload.get("kind") == "test_feedback"
            ]
            kv_pct = (
                round((agent.metrics.cached_tokens / agent.metrics.prompt_tokens) * 100.0, 1)
                if agent.metrics.prompt_tokens > 0
                else 0.0
            )
            summary = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "scenario": "Golden Java 17 Order Duplicate-Cancel & Rollback Atomicity (PROJECT_REVIEW §6)",
                "task_id": task_id,
                "base_commit": base_commit,
                "execution_epoch": epoch,
                "worker_id": worker_id,
                "status": details_after["status"],
                "repair_verdict": details_after["repairVerdict"],
                "review_status": details_after["reviewStatus"],
                "patch_sha256": patch_sha,
                "changed_files": details_after["patch"]["changedFiles"],
                "lines_added": details_after["patch"]["linesAdded"],
                "lines_deleted": details_after["patch"]["linesDeleted"],
                "steps": agent.n_calls,
                "prompt_tokens": agent.metrics.prompt_tokens,
                "cached_tokens": agent.metrics.cached_tokens,
                "kv_cache_hit_pct": kv_pct,
                "cost_usd": round(float(agent.cost), 6),
                "feedback_replan_events": fb_events,
                "pre_test_exit_code": details_after["verification"]["preTestExitCode"],
                "post_test_exit_code": details_after["verification"]["postTestExitCode"],
                "regression_exit_code": details_after["verification"]["regressionExitCode"],
                "independent_clean_replay_pass": True,
                "sandbox_active_leases_after": pool_after["activeLeaseCount"],
                "wall_time_sec": wall_s,
            }
            (out_dir / "changes.patch").write_bytes(dl.content)
            (out_dir / "verification.json").write_text(json.dumps(ver_report_holder["report"], indent=2), encoding="utf-8")
            (out_dir / "result_details.json").write_text(json.dumps(details_after, indent=2), encoding="utf-8")
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

            report_md = f"""# Golden End-to-End Acceptance Report — Order Duplicate-Cancel & Rollback Atomicity

- **Measured At**: `{summary['timestamp']}`
- **Stack**: `CraftRuntime` (Java 17 + Spring Boot 3.3.5 + Flyway V1–V17) × `PatchCraft` (Python 3.13 + DeepSeek `deepseek-chat` via CraftRuntime `/v1` Proxy)
- **Task ID**: `{task_id}` | **Execution Epoch**: `{epoch}` (`{worker_id}`) | **Base Commit**: `{base_commit}`
- **Lifecycle Status**: `{summary['status']}` | **Business Repair Verdict**: **`{summary['repair_verdict']}`** | **Human Review**: **`{summary['review_status']}`**

## End-to-End Verification Evidence
| Check | Outcome |
| :--- | :--- |
| Idempotent Task Admission (`Idempotency-Key`) | **PASS** (duplicate returned identical `{task_id}`) |
| Agent Steps / KV-Cache Hit / Cost | `{summary['steps']}` steps / `{kv_pct}%` KV-Cache / `${summary['cost_usd']:.6f}` (`{wall_s}s` total wall) |
| Changed Files & Diff Size | `{', '.join(summary['changed_files'])}` (`+{summary['lines_added']}/-{summary['lines_deleted']}`) |
| Clean Base-Commit Pre-Test (`OrderCancelSequentialTest`) | **REPRODUCED** (`exit_code={summary['pre_test_exit_code']}`) |
| Clean Post-Patch Sequential + Rollback Test | **PASS** (`exit_code={summary['post_test_exit_code']}`) |
| Clean Post-Patch 16-Thread × 12-Round Concurrency Test | **PASS** (`exit_code={summary['regression_exit_code']}`) |
| Uncovered Risks Reported by `GET /api/tasks/{{id}}/result` | `0` |
| Stale Patch SHA-256 Review Guard (`POST /review`) | **BLOCKED (`HTTP 409 PATCH_VERSION_MISMATCH`)** |
| Post-Sandbox-Recycle Download (`pool_active=0`) + Independent Local Replay | **PASS** (`SHA-256={patch_sha}`) |
| Test-Feedback Replan Events Triggered | `{len(fb_events)}` |

## Verified Patch (`changes.patch`)
```diff
{dl.text.strip()}
```
"""
            (out_dir / "report.md").write_text(report_md, encoding="utf-8")
            print(report_md)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_fh.close()


if __name__ == "__main__":
    main()
