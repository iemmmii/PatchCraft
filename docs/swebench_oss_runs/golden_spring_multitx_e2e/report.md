# Wave 2.3 Flagship Acceptance Report — Spring Boot 3.3.5 Multi-Transaction Order Cancel (V1 -> Review -> V2)

- **Measured At**: `2027-01-02T09:55:26.212128+00:00`
- **Stack**: `CraftRuntime` (Java 17 + Spring Boot 3.3.5 + Flyway V1–V18) × `PatchCraft` (Python 3.13 + DeepSeek `deepseek-chat`)
- **Task ID**: `task_191a25ff43b2` (Batch-submitted `STRICT_TESTS`) | **Follow-Up Task ID**: `task_690de429cb65` | **Base Commit**: `22c0aff48ec0ff3ace50f31901c386192484f3ea`
- **Final State**: `status=COMPLETED` | `repair_verdict=VERIFIED` | `review_status=ACCEPTED` | `pool_active=0`

## End-to-End Milestone Verification
| Check | Outcome |
| :--- | :--- |
| Batch Strict Submission + Follow-Up Inheritance (F21/F22/F28) | **PASS** (`baseCommit`, `STRICT_TESTS`, `verifyCommand`, `regressionCommand` preserved across batch & `CHANGES_REQUESTED` follow-up) |
| Stage 1 (V1 Single-JVM Lock) | `12` steps; sequential+rollback `verified=True`; 2-instance multi-tx concurrency `exit_code=1` |
| Human `CHANGES_REQUESTED` + Idempotent Double-Click (F28) | **PASS** (exact 1 follow-up task `task_690de429cb65`, duplicate click returned same `reviewId`) |
| Unverified V2 Accept Guard with Exact V2 SHA-256 (F23) | **BLOCKED (`HTTP 409 UNVERIFIED_PATCH_BLOCKED`)** |
| Stage 2 (V2 DB Atomic Conditional UPDATE) | `16` steps; clean-base `pre_rc=1` -> `post_rc=0` -> multi-tx `regr_rc=0` |
| Stale V1 Run Report Archival Isolation (F34) | **PASS** (late failing report for `vrun_244221672b91` archived as `FAILED_STALE_RUN`; V2 stayed `verified=true`) |
| V1 & V2 Immutable Revisions & Independent Download (F40) | **PASS** (`2` revisions downloaded independently; `v1_to_v2.diff` archived; clean-clone V2 `mvn -o test` replay **PASS**) |
| Efficiency & Cost | `V1=12` + `V2=16` steps / `91.2%` KV-Cache / `$0.006125` (`139.93s` total wall) |
| Uncovered Risks Reported by `GET /api/tasks/{id}/result` | `0` |

## F30 Layered Acceptance Matrix (WAVE1_REVIEW §3 D5)
| Criterion | Verdict | Notes |
| :--- | :---: | :--- |
| **F30-A** Spring `@Transactional` Integration | **PASS** | Executed via real Spring Boot 3.3.5 `@SpringBootTest` proxy + Spring Data JPA |
| **F30-B** Two Independent DB Transactions Race | **PASS** | Two separate `OrderCancelService` instances synced via `CyclicBarrier` (5 rounds × same order + 6 concurrent distinct orders) |
| **F30-C** MySQL 8 Dedicated Container | **NOT_RUN** | Verified on H2 2.2 (`MODE=MySQL;DATABASE_TO_LOWER=TRUE` MVCC); MySQL 8 Docker container not started in this run |
| **F30-D** Rollback Consistency in Fresh Transaction | **PASS** | Unknown-SKU restock throws inside `@Transactional`; new `REQUIRES_NEW` tx confirms order stayed `PAID` & `cancelCount=0` |
| **F30-E** Clean-Base Independent Download Replay | **PASS** | Downloaded V2 (`SHA-256=c8774802b0a2...`) applied on fresh clone at `22c0aff48ec0` and passed full Maven test suites |

## Verified V2 Patch (`v2.patch`)
```diff
diff --git a/src/main/java/com/commerce/repo/InventoryRepository.java b/src/main/java/com/commerce/repo/InventoryRepository.java
index c7b4b3a..c1e723a 100644
--- a/src/main/java/com/commerce/repo/InventoryRepository.java
+++ b/src/main/java/com/commerce/repo/InventoryRepository.java
@@ -2,6 +2,21 @@ package com.commerce.repo;
 
 import com.commerce.model.InventoryEntity;
 import org.springframework.data.jpa.repository.JpaRepository;
+import org.springframework.data.jpa.repository.Modifying;
+import org.springframework.data.jpa.repository.Query;
+import org.springframework.data.repository.query.Param;
+import org.springframework.transaction.annotation.Transactional;
 
 public interface InventoryRepository extends JpaRepository<InventoryEntity, String> {
+
+    /**
+     * Atomic SQL restock: the increment happens inside the database, so concurrent restocks of
+     * the same SKU can never lose an update (no read-modify-write round trip).
+     *
+     * @return number of rows updated (0 = unknown SKU, caller must fail and roll back)
+     */
+    @Modifying(clearAutomatically = true, flushAutomatically = true)
+    @Transactional
+    @Query("UPDATE InventoryEntity i SET i.availableQty = i.availableQty + :delta WHERE i.sku = :sku")
+    int restockAtomically(@Param("sku") String sku, @Param("delta") int delta);
 }
diff --git a/src/main/java/com/commerce/repo/OrderRepository.java b/src/main/java/com/commerce/repo/OrderRepository.java
index 46c76c5..c01f6db 100644
--- a/src/main/java/com/commerce/repo/OrderRepository.java
+++ b/src/main/java/com/commerce/repo/OrderRepository.java
@@ -2,6 +2,26 @@ package com.commerce.repo;
 
 import com.commerce.model.OrderEntity;
 import org.springframework.data.jpa.repository.JpaRepository;
+import org.springframework.data.jpa.repository.Modifying;
+import org.springframework.data.jpa.repository.Query;
+import org.springframework.data.repository.query.Param;
+import org.springframework.transaction.annotation.Transactional;
 
 public interface OrderRepository extends JpaRepository<OrderEntity, String> {
+
+    /**
+     * DB-level atomic conditional transition PAID -> CANCELLED.
+     *
+     * <p>The {@code status = 'PAID'} predicate is evaluated by the database inside a single
+     * UPDATE statement, so exactly one of N concurrent transactions (even across independent
+     * JVM instances sharing the same database) can win the row: the losers observe 0 updated
+     * rows and therefore must NOT restock inventory.</p>
+     *
+     * @return number of rows updated (1 = this transaction won the cancel, 0 = already cancelled)
+     */
+    @Modifying(clearAutomatically = true, flushAutomatically = true)
+    @Transactional
+    @Query("UPDATE OrderEntity o SET o.status = 'CANCELLED', o.cancelCount = o.cancelCount + 1 "
+            + "WHERE o.orderId = :orderId AND o.status = 'PAID'")
+    int markCancelledIfPaid(@Param("orderId") String orderId);
 }
diff --git a/src/main/java/com/commerce/service/OrderCancelService.java b/src/main/java/com/commerce/service/OrderCancelService.java
index 06a85cd..bce45f1 100644
--- a/src/main/java/com/commerce/service/OrderCancelService.java
+++ b/src/main/java/com/commerce/service/OrderCancelService.java
@@ -1,6 +1,5 @@
 package com.commerce.service;
 
-import com.commerce.model.InventoryEntity;
 import com.commerce.model.OrderEntity;
 import com.commerce.repo.InventoryRepository;
 import com.commerce.repo.OrderRepository;
@@ -10,12 +9,23 @@ import org.springframework.transaction.annotation.Transactional;
 /**
  * Coordinates transactional order cancellation and inventory restocking.
  *
- * BUGS on baseline:
- * 1. Does NOT reject SHIPPED orders (erroneously cancels them and restocks inventory).
- * 2. Performs non-atomic read-modify-write on BOTH orders and inventory inside separate transactions,
- *    allowing two concurrent transactions (e.g. 2 app instances sharing the same DB) to BOTH read
- *    status=PAID and double-restock inventory!
- * 3. Silently ignores missing SKU in inventory instead of failing & rolling back order status.
+ * <p>Concurrency is enforced by the DATABASE, not by a JVM-local monitor: a
+ * {@code synchronized} block only serialises threads inside one JVM, so two independent
+ * application instances sharing the same database could both read {@code status = PAID} and
+ * double-restock inventory. Instead we rely on:</p>
+ *
+ * <ul>
+ *   <li>{@link OrderRepository#markCancelledIfPaid(String)} &mdash; a single conditional
+ *       {@code UPDATE ... WHERE status = 'PAID'}; the database guarantees exactly one
+ *       transaction wins the row, every loser sees 0 updated rows and skips the restock.</li>
+ *   <li>{@link InventoryRepository#restockAtomically(String, int)} &mdash; an atomic
+ *       {@code SET available_qty = available_qty + :delta}, so concurrent restocks of the same
+ *       SKU can never lose an update.</li>
+ * </ul>
+ *
+ * <p>Both methods are annotated {@code @Transactional} on the repository itself, so the atomic
+ * statements are transactional even when this service is instantiated directly (no Spring proxy,
+ * e.g. a second pod constructed with {@code new OrderCancelService(orderRepo, inventoryRepo)}).</p>
  */
 @Service
 public class OrderCancelService {
@@ -27,29 +37,61 @@ public class OrderCancelService {
         this.inventoryRepo = inventoryRepo;
     }
 
+    /**
+     * Cancels an order and restocks its inventory.
+     *
+     * <p>Annotated {@code @Transactional} as well as {@link #cancelOrderWithHook(String, Runnable)}
+     * so that the self-invocation below never bypasses the transaction / rollback boundary when
+     * this bean is called through a Spring proxy.</p>
+     *
+     * @return {@code true} if this call performed the cancellation, {@code false} if the order was
+     *         already cancelled (idempotent no-op)
+     */
+    @Transactional(rollbackFor = Exception.class)
     public boolean cancelOrder(String orderId) {
         return cancelOrderWithHook(orderId, null);
     }
 
-    @Transactional
+    /**
+     * Cancels an order and restocks its inventory, running {@code midTxHook} in the middle of the
+     * transaction (used by tests to force interleaving of two concurrent transactions).
+     *
+     * @return {@code true} if this call performed the cancellation, {@code false} if the order was
+     *         already cancelled (idempotent no-op)
+     * @throws IllegalArgumentException if the order does not exist, or if the SKU has no inventory
+     *                                  row (which rolls back the order status change)
+     * @throws IllegalStateException    if the order has already been shipped
+     */
+    @Transactional(rollbackFor = Exception.class)
     public boolean cancelOrderWithHook(String orderId, Runnable midTxHook) {
         OrderEntity order = orderRepo.findById(orderId)
                 .orElseThrow(() -> new IllegalArgumentException("Order not found: " + orderId));
+
         if (order.getStatus() == OrderEntity.Status.CANCELLED) {
             return false;
         }
+        if (order.getStatus() == OrderEntity.Status.SHIPPED) {
+            throw new IllegalStateException("Cannot cancel shipped order: " + orderId);
+        }
+
         if (midTxHook != null) {
             midTxHook.run();
         }
-        order.setStatus(OrderEntity.Status.CANCELLED);
-        order.setCancelCount(order.getCancelCount() + 1);
-        orderRepo.saveAndFlush(order);
-
-        InventoryEntity inv = inventoryRepo.findById(order.getSku()).orElse(null);
-        if (inv != null) {
-            inv.setAvailableQty(inv.getAvailableQty() + order.getQuantity());
-            inventoryRepo.saveAndFlush(inv);
+
+        // Atomic conditional transition PAID -> CANCELLED. Only the transaction that actually
+        // flips the row (1 updated row) is allowed to restock; concurrent losers get 0 rows.
+        int updated = orderRepo.markCancelledIfPaid(orderId);
+        if (updated == 0) {
+            return false;
         }
+
+        // Atomic SQL restock. A missing SKU updates 0 rows -> fail loudly so @Transactional
+        // rolls back the order status change above as well.
+        int restocked = inventoryRepo.restockAtomically(order.getSku(), order.getQuantity());
+        if (restocked == 0) {
+            throw new IllegalArgumentException("Inventory not found for SKU: " + order.getSku());
+        }
+
         return true;
     }
 }
```
