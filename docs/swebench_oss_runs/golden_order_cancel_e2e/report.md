# Golden End-to-End Acceptance Report — Order Duplicate-Cancel & Rollback Atomicity

- **Measured At**: `2027-01-02T07:53:31.321160+00:00`
- **Stack**: `CraftRuntime` (Java 17 + Spring Boot 3.3.5 + Flyway V1–V17) × `PatchCraft` (Python 3.13 + DeepSeek `deepseek-chat` via CraftRuntime `/v1` Proxy)
- **Task ID**: `task_75ee647bd574` | **Execution Epoch**: `2` (`golden-worker-1`) | **Base Commit**: `91b18be6bc8c80c2a32c3645ad72a079db20547c`
- **Lifecycle Status**: `COMPLETED` | **Business Repair Verdict**: **`VERIFIED`** | **Human Review**: **`ACCEPTED`**

## End-to-End Verification Evidence
| Check | Outcome |
| :--- | :--- |
| Idempotent Task Admission (`Idempotency-Key`) | **PASS** (duplicate returned identical `task_75ee647bd574`) |
| Agent Steps / KV-Cache Hit / Cost | `11` steps / `82.2%` KV-Cache / `$0.002345` (`37.77s` total wall) |
| Changed Files & Diff Size | `src/com/commerce/service/InventoryService.java, src/com/commerce/service/OrderCancelService.java` (`+24/-23`) |
| Clean Base-Commit Pre-Test (`OrderCancelSequentialTest`) | **REPRODUCED** (`exit_code=1`) |
| Clean Post-Patch Sequential + Rollback Test | **PASS** (`exit_code=0`) |
| Clean Post-Patch 16-Thread × 12-Round Concurrency Test | **PASS** (`exit_code=0`) |
| Uncovered Risks Reported by `GET /api/tasks/{id}/result` | `0` |
| Stale Patch SHA-256 Review Guard (`POST /review`) | **BLOCKED (`HTTP 409 PATCH_VERSION_MISMATCH`)** |
| Post-Sandbox-Recycle Download (`pool_active=0`) + Independent Local Replay | **PASS** (`SHA-256=a1f8385413241e0b29ed64119bf198d5e3459cc6aa722b500653da77a213f44f`) |
| Test-Feedback Replan Events Triggered | `0` |

## Verified Patch (`changes.patch`)
```diff
diff --git a/src/com/commerce/service/InventoryService.java b/src/com/commerce/service/InventoryService.java
index c8ab36b..3b114dc 100644
--- a/src/com/commerce/service/InventoryService.java
+++ b/src/com/commerce/service/InventoryService.java
@@ -1,10 +1,10 @@
 package com.commerce.service;
 
-import java.util.HashMap;
 import java.util.Map;
+import java.util.concurrent.ConcurrentHashMap;
 
 public class InventoryService {
-    private final Map<String, Integer> stock = new HashMap<>();
+    private final Map<String, Integer> stock = new ConcurrentHashMap<>();
 
     public void setStock(String sku, int qty) {
         stock.put(sku, qty);
@@ -22,12 +22,12 @@ public class InventoryService {
         if (delta <= 0) {
             throw new IllegalArgumentException("delta must be positive");
         }
-        Integer cur = stock.get(sku);
-        if (cur == null) {
-            throw new IllegalArgumentException("Unknown SKU: " + sku);
-        }
-        // Artificial micro-delay exposes non-atomic read-modify-write under concurrent restocks
-        Thread.yield();
-        stock.put(sku, cur + delta);
+        // Atomic read-modify-write: validate existence and update under the map's per-key lock.
+        stock.compute(sku, (k, cur) -> {
+            if (cur == null) {
+                throw new IllegalArgumentException("Unknown SKU: " + sku);
+            }
+            return cur + delta;
+        });
     }
 }
diff --git a/src/com/commerce/service/OrderCancelService.java b/src/com/commerce/service/OrderCancelService.java
index 4ee4b2c..25fcdd7 100644
--- a/src/com/commerce/service/OrderCancelService.java
+++ b/src/com/commerce/service/OrderCancelService.java
@@ -5,11 +5,11 @@ import com.commerce.repo.OrderRepository;
 
 /**
  * Coordinates order cancellation and inventory restocking.
- * BUGS:
- * 1. Non-atomic check-then-act allows concurrent cancelOrder() calls to both pass the status check
- *    and restock inventory multiple times!
- * 2. Even on sequential calls, status is mutated BEFORE inventoryService.restock(), so if restock()
- *    throws (e.g. invalid SKU), the order is left permanently CANCELLED instead of rolling back!
+ *
+ * Cancellation is performed atomically per order: the status check, the restock and the
+ * status transition happen while holding the order's monitor, so concurrent callers can
+ * never both observe a non-cancelled order. The status is only mutated after the restock
+ * succeeds, so a failing restock leaves the order in its previous state.
  */
 public class OrderCancelService {
     private final OrderRepository orderRepo;
@@ -25,15 +25,16 @@ public class OrderCancelService {
         if (order == null) {
             throw new IllegalArgumentException("Order not found: " + orderId);
         }
-        if (order.getStatus() == Order.Status.CANCELLED) {
-            return false;
+        synchronized (order) {
+            if (order.getStatus() == Order.Status.CANCELLED) {
+                return false;
+            }
+            // Restock first: if this throws, the order status is untouched (no rollback needed).
+            inventoryService.restock(order.getSku(), order.getQuantity());
+            order.setStatus(Order.Status.CANCELLED);
+            order.incrementCancelCount();
+            orderRepo.save(order);
+            return true;
         }
-        // Simulates small persistence/audit latency between check and status update
-        Thread.yield();
-        order.setStatus(Order.Status.CANCELLED);
-        order.incrementCancelCount();
-        inventoryService.restock(order.getSku(), order.getQuantity());
-        orderRepo.save(order);
-        return true;
     }
 }
```
