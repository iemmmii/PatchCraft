"""Live DeepSeek Real Java 17 Multi-File Repair Benchmark + Holdout Concurrency Verification.

Constructs a realistic 5-file Java 17 order/inventory microservice with 3 interacting bugs across
`InventoryService.java` and `OrderProcessor.java` (race-prone stock reservation, non-idempotent
double-refund cancellation, and duplicate orderId overwrite), runs live `deepseek/deepseek-chat`
through `PatchCraftAgent` with:
  - Tree-sitter Java AST `<repo_map>`
  - Tree-sitter Symbol & Reference Search (`patchcraft-find-symbol`, `patchcraft-find-refs`)
  - StructuredFileEditor + zero-latency Tree-sitter Java AST diagnostics (`patchcraft-edit`)
  - Persistent `patchcraft-todo` planning
  - Pre-submission `SubmissionGuard` (anti-test-tampering + Tree-sitter syntax check)
  - Cross-task `EpisodicMemoryStore` auto-distillation

Then verifies the exported unified diff inside an isolated Git worktree using `HoldoutPatchVerifier`
against a hidden 16-thread Java 17 concurrency stress Holdout Test, and archives a reproducible
report to `docs/eval_runs/deepseek_java17_repair/`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import dotenv
import litellm

from minisweagent.models.litellm_model import LitellmModel
from patchcraft.agents import PatchCraftAgent
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.eval import HoldoutPatchVerifier
from patchcraft.memory import EpisodicMemoryStore


def resolve_jdk_bin_dir() -> Path | None:
    """Locate a runnable JDK bin directory containing both javac and java."""
    candidates: list[Path] = []
    javac = shutil.which("javac")
    if javac:
        candidates.append(Path(javac).resolve().parent)
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]) / "bin")
    candidates.extend([Path(r"D:\Java\jdk-17\bin"), Path(r"C:\Program Files\Java\jdk-17\bin")])

    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        javac_bin = resolved / ("javac.exe" if os.name == "nt" else "javac")
        if not javac_bin.is_file():
            continue
        try:
            probe = subprocess.run(
                [str(javac_bin), "-version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if probe.returncode == 0:
                return resolved
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def build_java17_order_repo(repo_dir: Path) -> str:
    """Create a 5-file Java 17 order/inventory repo with 3 interacting bugs and a hidden holdout test patch."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / ".gitignore").write_text("build/\n*.class\n", encoding="utf-8")

    src_pkg = repo_dir / "src" / "com" / "shop"
    test_pkg = repo_dir / "test" / "com" / "shop"
    src_pkg.mkdir(parents=True, exist_ok=True)
    test_pkg.mkdir(parents=True, exist_ok=True)

    (src_pkg / "OrderStatus.java").write_text(
        """package com.shop;

public enum OrderStatus {
    ACTIVE,
    CANCELLED
}
""",
        encoding="utf-8",
    )

    (src_pkg / "Order.java").write_text(
        """package com.shop;

public final class Order {
    private final String orderId;
    private final String sku;
    private final int quantity;
    private volatile OrderStatus status;

    public Order(String orderId, String sku, int quantity) {
        this.orderId = orderId;
        this.sku = sku;
        this.quantity = quantity;
        this.status = OrderStatus.ACTIVE;
    }

    public String getOrderId() {
        return orderId;
    }

    public String getSku() {
        return sku;
    }

    public int getQuantity() {
        return quantity;
    }

    public OrderStatus getStatus() {
        return status;
    }

    public void setStatus(OrderStatus status) {
        this.status = status;
    }
}
""",
        encoding="utf-8",
    )

    (src_pkg / "InventoryService.java").write_text(
        """package com.shop;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public class InventoryService {
    private final Map<String, Integer> stock = new ConcurrentHashMap<>();

    public void addStock(String sku, int quantity) {
        if (quantity < 0) {
            throw new IllegalArgumentException("quantity must be non-negative");
        }
        stock.merge(sku, quantity, Integer::sum);
    }

    public int availableStock(String sku) {
        return stock.getOrDefault(sku, 0);
    }

    public boolean reserve(String sku, int quantity) {
        // BUG 1: Non-atomic check-then-act allows overselling under concurrency,
        // and does not reject quantity <= 0.
        int current = stock.getOrDefault(sku, 0);
        if (current < quantity) {
            return false;
        }
        stock.put(sku, current - quantity);
        return true;
    }

    public void release(String sku, int quantity) {
        // BUG 2: Does not reject quantity <= 0.
        stock.merge(sku, quantity, Integer::sum);
    }
}
""",
        encoding="utf-8",
    )

    (src_pkg / "OrderProcessor.java").write_text(
        """package com.shop;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public class OrderProcessor {
    private final InventoryService inventory;
    private final Map<String, Order> orders = new ConcurrentHashMap<>();

    public OrderProcessor(InventoryService inventory) {
        this.inventory = inventory;
    }

    public Order createOrder(String orderId, String sku, int quantity) {
        // BUG 3: Does not reject duplicate orderId (overwrites existing order and leaks its stock)
        // and does not validate quantity > 0.
        if (!inventory.reserve(sku, quantity)) {
            throw new IllegalStateException("Insufficient stock for sku: " + sku);
        }
        Order order = new Order(orderId, sku, quantity);
        orders.put(orderId, order);
        return order;
    }

    public boolean cancelOrder(String orderId) {
        Order order = orders.get(orderId);
        if (order == null) {
            return false;
        }
        // BUG 4: Non-idempotent & non-atomic cancellation releases inventory twice if called again or concurrently!
        order.setStatus(OrderStatus.CANCELLED);
        inventory.release(order.getSku(), order.getQuantity());
        return true;
    }

    public Order getOrder(String orderId) {
        return orders.get(orderId);
    }
}
""",
        encoding="utf-8",
    )

    (test_pkg / "OrderProcessorTest.java").write_text(
        """package com.shop;

public class OrderProcessorTest {
    private static void assertTrue(boolean cond, String msg) {
        if (!cond) {
            throw new AssertionError(msg);
        }
    }

    private static void assertEquals(int expected, int actual, String msg) {
        if (expected != actual) {
            throw new AssertionError(msg + " (expected=" + expected + ", actual=" + actual + ")");
        }
    }

    public static void main(String[] args) {
        InventoryService inv = new InventoryService();
        inv.addStock("SKU-1", 10);
        OrderProcessor processor = new OrderProcessor(inv);

        Order o1 = processor.createOrder("ORD-1", "SKU-1", 4);
        assertEquals(6, inv.availableStock("SKU-1"), "Stock after createOrder");
        assertTrue(o1.getStatus() == OrderStatus.ACTIVE, "Order should be ACTIVE");

        // Cancelling once returns true and restores stock to 10
        assertTrue(processor.cancelOrder("ORD-1"), "First cancel must return true");
        assertEquals(10, inv.availableStock("SKU-1"), "Stock after first cancel");

        // Cancelling a second time MUST return false and NOT double-refund stock
        assertTrue(!processor.cancelOrder("ORD-1"), "Second cancel must return false");
        assertEquals(10, inv.availableStock("SKU-1"), "Stock must stay 10 after duplicate cancel");

        // Duplicate orderId must throw IllegalArgumentException without consuming stock
        Order o2 = processor.createOrder("ORD-2", "SKU-1", 3);
        assertEquals(7, inv.availableStock("SKU-1"), "Stock after ORD-2");
        boolean dupRejected = false;
        try {
            processor.createOrder("ORD-2", "SKU-1", 2);
        } catch (IllegalArgumentException expected) {
            dupRejected = true;
        }
        assertTrue(dupRejected, "Duplicate orderId must throw IllegalArgumentException");
        assertEquals(7, inv.availableStock("SKU-1"), "Duplicate orderId must not leak stock");

        System.out.println("OrderProcessorTest PASSED");
    }
}
""",
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial java17 order service"], cwd=str(repo_dir), check=True, capture_output=True)

    # Hidden multi-threaded concurrency stress Holdout Test
    holdout_file = test_pkg / "OrderProcessorHoldoutTest.java"
    holdout_file.write_text(
        """package com.shop;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

public class OrderProcessorHoldoutTest {
    private static void assertTrue(boolean cond, String msg) {
        if (!cond) {
            throw new AssertionError(msg);
        }
    }

    private static void assertEquals(int expected, int actual, String msg) {
        if (expected != actual) {
            throw new AssertionError(msg + " (expected=" + expected + ", actual=" + actual + ")");
        }
    }

    public static void main(String[] args) throws Exception {
        // 1. Validate invalid quantities (<= 0) throw IllegalArgumentException
        InventoryService valInv = new InventoryService();
        valInv.addStock("SKU-VAL", 10);
        boolean badReserve = false;
        try {
            valInv.reserve("SKU-VAL", 0);
        } catch (IllegalArgumentException expected) {
            badReserve = true;
        }
        assertTrue(badReserve, "reserve(qty <= 0) must throw IllegalArgumentException");

        boolean badRelease = false;
        try {
            valInv.release("SKU-VAL", -3);
        } catch (IllegalArgumentException expected) {
            badRelease = true;
        }
        assertTrue(badRelease, "release(qty <= 0) must throw IllegalArgumentException");

        OrderProcessor valProc = new OrderProcessor(valInv);
        boolean badOrderQty = false;
        try {
            valProc.createOrder("ORD-BAD", "SKU-VAL", 0);
        } catch (IllegalArgumentException expected) {
            badOrderQty = true;
        }
        assertTrue(badOrderQty, "createOrder(qty <= 0) must throw IllegalArgumentException");

        // 2. High-concurrency oversell test: 50 units stock, 80 threads each buying 1 unit
        InventoryService raceInv = new InventoryService();
        raceInv.addStock("SKU-HOT", 50);
        OrderProcessor raceProc = new OrderProcessor(raceInv);

        int buyers = 80;
        ExecutorService pool = Executors.newFixedThreadPool(16);
        CountDownLatch startGate = new CountDownLatch(1);
        AtomicInteger succeeded = new AtomicInteger(0);
        AtomicInteger outOfStock = new AtomicInteger(0);
        List<Future<?>> futures = new ArrayList<>();
        for (int i = 0; i < buyers; i++) {
            final int idx = i;
            futures.add(pool.submit(() -> {
                try {
                    startGate.await();
                    raceProc.createOrder("HOT-" + idx, "SKU-HOT", 1);
                    succeeded.incrementAndGet();
                } catch (IllegalStateException oos) {
                    outOfStock.incrementAndGet();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }));
        }
        startGate.countDown();
        for (Future<?> f : futures) {
            f.get();
        }
        assertEquals(50, succeeded.get(), "Exactly 50 concurrent orders must succeed");
        assertEquals(30, outOfStock.get(), "Exactly 30 concurrent orders must fail with insufficient stock");
        assertEquals(0, raceInv.availableStock("SKU-HOT"), "No overselling allowed; stock must be 0");

        // 3. High-concurrency duplicate-cancel storm: 16 threads cancel the SAME order simultaneously
        InventoryService cancelInv = new InventoryService();
        cancelInv.addStock("SKU-C", 20);
        OrderProcessor cancelProc = new OrderProcessor(cancelInv);
        cancelProc.createOrder("ORD-RACE-CANCEL", "SKU-C", 7);
        assertEquals(13, cancelInv.availableStock("SKU-C"), "Stock before cancel storm");

        CountDownLatch cancelGate = new CountDownLatch(1);
        AtomicInteger cancelWins = new AtomicInteger(0);
        List<Future<?>> cancelFutures = new ArrayList<>();
        for (int i = 0; i < 16; i++) {
            cancelFutures.add(pool.submit(() -> {
                try {
                    cancelGate.await();
                    if (cancelProc.cancelOrder("ORD-RACE-CANCEL")) {
                        cancelWins.incrementAndGet();
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }));
        }
        cancelGate.countDown();
        for (Future<?> f : cancelFutures) {
            f.get();
        }
        pool.shutdown();

        assertEquals(1, cancelWins.get(), "Exactly 1 thread must win concurrent cancelOrder");
        assertEquals(20, cancelInv.availableStock("SKU-C"), "Stock must be restored exactly once to 20");
        System.out.println("OrderProcessorHoldoutTest PASSED");
    }
}
""",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "test/com/shop/OrderProcessorHoldoutTest.java"], cwd=str(repo_dir), check=True)
    holdout_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "test/com/shop/OrderProcessorHoldoutTest.java"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True)
    if holdout_file.exists():
        holdout_file.unlink()
    return holdout_patch


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[3]
    env_file = pkg_root / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY required in patchcraft/.env")

    jdk_bin = resolve_jdk_bin_dir()
    if jdk_bin is None:
        raise SystemExit("JDK 17 (javac + java) not found on host")

    litellm.suppress_debug_info = True
    java_env = {"PATH": f"{jdk_bin}{os.pathsep}{os.environ.get('PATH', '')}"}

    unit_cmd = (
        "mkdir -p build && javac -d build src/com/shop/*.java test/com/shop/OrderProcessorTest.java "
        "&& java -cp build com.shop.OrderProcessorTest"
    )
    holdout_cmd = (
        "mkdir -p build && javac -d build src/com/shop/*.java test/com/shop/*.java "
        "&& java -cp build com.shop.OrderProcessorTest "
        "&& java -cp build com.shop.OrderProcessorHoldoutTest"
    )

    task_prompt = (
        "Fix all concurrency, idempotency, and input-validation bugs in this Java 17 order/inventory service:\n"
        "1. `InventoryService`: make `reserve(sku, qty)` strictly atomic/thread-safe (prevent overselling under concurrency, e.g. `ConcurrentHashMap.compute`), "
        "and reject `quantity <= 0` with `IllegalArgumentException` in both `reserve` and `release`.\n"
        "2. `OrderProcessor`: make `createOrder(orderId, sku, qty)` reject `quantity <= 0` and duplicate `orderId` with `IllegalArgumentException` "
        "(without reserving or leaking inventory for duplicate IDs; handle concurrent creation of the same orderId safely).\n"
        "3. `OrderProcessor`: make `cancelOrder(orderId)` strictly idempotent and thread-safe so concurrent or repeated cancellations restore inventory at most once and return `true` only once.\n"
        "4. Do NOT edit `test/com/shop/OrderProcessorTest.java`.\n"
        f"5. Verify using `{unit_cmd}`, then finish with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
    )

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pc_live_java17_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo_dir = tmp / "java_shop_repo"
        holdout_patch = build_java17_order_repo(repo_dir)

        # Confirm baseline test fails before agent edits
        baseline_env = LocalWorkspaceEnvironment(cwd=str(repo_dir), timeout=30, env=java_env)
        baseline_run = baseline_env.execute({"command": unit_cmd})
        assert int(baseline_run.get("returncode", 0)) != 0, "Expected baseline Java test to fail before repair!"

        wt_mgr = GitWorktreeManager(repo_dir, worktree_base_dir=tmp / "agent_wt")
        memory_store = EpisodicMemoryStore(tmp / "episodic_memory.jsonl")
        with wt_mgr.session("java17_live", base_ref="HEAD") as wt:
            model = LitellmModel(
                model_name="deepseek/deepseek-chat",
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={"api_key": api_key, "temperature": 0.0},
            )
            exec_env = LocalWorkspaceEnvironment(cwd=str(wt.worktree_path), timeout=45, env=java_env)
            agent = PatchCraftAgent(
                model=model,
                env=exec_env,
                memory_store=memory_store,
                task_id="live_java17_order_repair",
                step_limit=14,
                cost_limit=0.35,
                enable_repo_map=True,
                repo_root_for_map=str(wt.worktree_path),
                workspace_root_for_editor=str(wt.worktree_path),
                enable_episodic_memory=True,
                memory_repo_name="java-shop-service",
                system_template=(
                    "You are PatchCraft, an autonomous software engineering agent.\n"
                    "Built-in workspace commands (run as standalone single-line commands, do NOT prefix with `cd`):\n"
                    "- `patchcraft-find-symbol <name>` / `patchcraft-find-refs <name>` (Tree-sitter AST symbol & reference search)\n"
                    "- `patchcraft-view <rel_path> <start_line> <end_line>`\n"
                    '- `patchcraft-edit {"path": "...", "old_str": "...", "new_str": "..."}` (unique exact replace + instant Tree-sitter Java AST diagnostics)\n'
                    '- `patchcraft-todo set [{"id":"1","content":"...","status":"in_progress"}]` / `patchcraft-todo update <id> done`\n'
                    "Do NOT use `python3` or write temporary files. After verifying `OrderProcessorTest` passes, immediately run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
                ),
                instance_template="{{ task }}",
                context={"context_class": "full"},
            )
            result = agent.run(task_prompt)
            model_patch = wt_mgr.export_patch(wt.worktree_path)

            # Inspect telemetry from agent messages & cache stats
            repo_map_text = str(agent.extra_template_vars.get("repo_map", ""))
            repo_map_chars = len(repo_map_text)
            tools_invoked: list[str] = []
            for msg in agent.messages:
                if msg.get("role") == "assistant":
                    extra = msg.get("extra") or {}
                    for act in extra.get("actions") or []:
                        cmd = str(act.get("command", "")).strip()
                        if cmd:
                            tools_invoked.append(cmd.splitlines()[0][:80])

            prompt_tokens = 0
            cached_tokens = 0
            completion_tokens = 0
            for msg in agent.messages:
                resp = (msg.get("extra") or {}).get("response") or {}
                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                details = usage.get("prompt_tokens_details") or {}
                cached_tokens += int(details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)

            lessons = memory_store.load_all()

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wt")
        verification = verifier.verify(
            repo_dir,
            model_patch,
            verify_command=holdout_cmd,
            holdout_test_patch=holdout_patch,
            disallow_test_edits=True,
            timeout_sec=45,
            env=java_env,
            task_id="java17_holdout",
        )

    wall_time = round(time.perf_counter() - started, 3)
    cache_hit_pct = round((cached_tokens / prompt_tokens * 100.0), 1) if prompt_tokens > 0 else 0.0
    cost_usd = round(float(getattr(agent, "cost", 0.0) or 0.0), 6)

    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_java17_repair"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "jdk_bin": str(jdk_bin),
        "exit_status": result.get("exit_status"),
        "steps_used": agent.n_calls,
        "wall_time_sec": wall_time,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_pct": cache_hit_pct,
        "completion_tokens": completion_tokens,
        "cost_usd": cost_usd,
        "repo_map_chars": repo_map_chars,
        "episodic_lessons_distilled": len(lessons),
        "tools_invoked": tools_invoked,
        "verification": verification.model_dump(mode="json"),
        "model_patch": model_patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Real Java 17 Multi-File Repair Benchmark",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            "- **Target Stack**: Multi-file Java 17 (`OrderStatus`, `Order`, `InventoryService`, `OrderProcessor`) compiled & tested via real JDK 17 `javac` + `java`",
            "- **Model**: `deepseek/deepseek-chat` (Tree-sitter Java AST `<repo_map>` + Symbol/Ref Search + Structured Editor Tree-sitter Diagnostics + SubmissionGuard + EpisodicMemoryStore)",
            f"- **Exit Status**: `{payload['exit_status']}` | **Steps**: `{payload['steps_used']}` | **Wall Time**: `{wall_time}s` | **Tree-sitter `<repo_map>`**: `{repo_map_chars}` chars",
            f"- **KV-Cache Hit Rate**: `{cache_hit_pct}%` (`{cached_tokens:,}` / `{prompt_tokens:,}` prompt tokens) | **Completion Tokens**: `{completion_tokens:,}`",
            f"- **Hidden 16-Thread Concurrency Holdout Test**: `{'PASS' if verification.resolved else 'FAIL'}` (Touched files: `{', '.join(verification.touched_files)}`, Diff churn: `{verification.total_churn}` lines, Disallowed test edits: `{len(verification.disallowed_test_edits)}`)",
            f"- **Episodic Memory Distilled**: `{len(lessons)}` lesson(s)",
            "",
            "## Tools Invoked",
            "```text",
            "\n".join(tools_invoked),
            "```",
            "",
            "## Verification Output",
            "```text",
            verification.test_output.strip(),
            "```",
            "",
            "## Exported Unified Patch",
            "```diff",
            model_patch.strip(),
            "```",
            "",
        ]
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    assert verification.resolved, f"Java 17 holdout verification failed: {verification.error}\n{verification.test_output}"


if __name__ == "__main__":
    main()
