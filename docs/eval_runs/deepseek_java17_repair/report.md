# PatchCraft Live DeepSeek Real Java 17 Multi-File Repair Benchmark

- **Measured At**: `2026-12-20T16:40:25.021788+00:00`
- **Target Stack**: Multi-file Java 17 (`OrderStatus`, `Order`, `InventoryService`, `OrderProcessor`) compiled & tested via real JDK 17 `javac` + `java`
- **Model**: `deepseek/deepseek-chat` (Tree-sitter Java AST `<repo_map>` + Symbol/Ref Search + Structured Editor Tree-sitter Diagnostics + SubmissionGuard + EpisodicMemoryStore)
- **Exit Status**: `Submitted` | **Steps**: `5` | **Wall Time**: `13.272s` | **Tree-sitter `<repo_map>`**: `1112` chars
- **KV-Cache Hit Rate**: `72.8%` (`8,448` / `11,603` prompt tokens) | **Completion Tokens**: `1,046`
- **Hidden 16-Thread Concurrency Holdout Test**: `PASS` (Touched files: `src/com/shop/InventoryService.java, src/com/shop/OrderProcessor.java`, Diff churn: `60` lines, Disallowed test edits: `0`)
- **Episodic Memory Distilled**: `1` lesson(s)

## Tools Invoked
```text
cat src/com/shop/InventoryService.java src/com/shop/OrderProcessor.java src/com/
sed -n '30,120p' /tmp/patchcraft_outputs/out_step_0001_01.log
cat src/com/shop/InventoryService.java; echo ====; cat src/com/shop/OrderProcess
cat > src/com/shop/InventoryService.java <<'EOF'
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
```

## Verification Output
```text
OrderProcessorTest PASSED
OrderProcessorHoldoutTest PASSED
```

## Exported Unified Patch
```diff
diff --git a/src/com/shop/InventoryService.java b/src/com/shop/InventoryService.java
index 3882dc4..0e4cb7b 100644
--- a/src/com/shop/InventoryService.java
+++ b/src/com/shop/InventoryService.java
@@ -18,18 +18,26 @@ public class InventoryService {
     }
 
     public boolean reserve(String sku, int quantity) {
-        // BUG 1: Non-atomic check-then-act allows overselling under concurrency,
-        // and does not reject quantity <= 0.
-        int current = stock.getOrDefault(sku, 0);
-        if (current < quantity) {
-            return false;
+        if (quantity <= 0) {
+            throw new IllegalArgumentException("quantity must be positive");
         }
-        stock.put(sku, current - quantity);
-        return true;
+        final boolean[] reserved = new boolean[1];
+        stock.compute(sku, (key, current) -> {
+            int available = (current == null) ? 0 : current;
+            if (available < quantity) {
+                reserved[0] = false;
+                return current;
+            }
+            reserved[0] = true;
+            return available - quantity;
+        });
+        return reserved[0];
     }
 
     public void release(String sku, int quantity) {
-        // BUG 2: Does not reject quantity <= 0.
+        if (quantity <= 0) {
+            throw new IllegalArgumentException("quantity must be positive");
+        }
         stock.merge(sku, quantity, Integer::sum);
     }
 }
diff --git a/src/com/shop/OrderProcessor.java b/src/com/shop/OrderProcessor.java
index b9ee86b..a39b29e 100644
--- a/src/com/shop/OrderProcessor.java
+++ b/src/com/shop/OrderProcessor.java
@@ -12,25 +12,45 @@ public class OrderProcessor {
     }
 
     public Order createOrder(String orderId, String sku, int quantity) {
-        // BUG 3: Does not reject duplicate orderId (overwrites existing order and leaks its stock)
-        // and does not validate quantity > 0.
+        if (quantity <= 0) {
+            throw new IllegalArgumentException("quantity must be positive");
+        }
+        if (orderId == null) {
+            throw new IllegalArgumentException("orderId must not be null");
+        }
+        if (orders.containsKey(orderId)) {
+            throw new IllegalArgumentException("Duplicate orderId: " + orderId);
+        }
+        Order order = new Order(orderId, sku, quantity);
+        // Atomically claim the orderId before reserving stock so concurrent
+        // creations of the same orderId cannot both reserve inventory.
+        Order existing = orders.putIfAbsent(orderId, order);
+        if (existing != null) {
+            throw new IllegalArgumentException("Duplicate orderId: " + orderId);
+        }
         if (!inventory.reserve(sku, quantity)) {
+            orders.remove(orderId, order);
             throw new IllegalStateException("Insufficient stock for sku: " + sku);
         }
-        Order order = new Order(orderId, sku, quantity);
-        orders.put(orderId, order);
         return order;
     }
 
     public boolean cancelOrder(String orderId) {
+        if (orderId == null) {
+            return false;
+        }
         Order order = orders.get(orderId);
         if (order == null) {
             return false;
         }
-        // BUG 4: Non-idempotent & non-atomic cancellation releases inventory twice if called again or concurrently!
-        order.setStatus(OrderStatus.CANCELLED);
-        inventory.release(order.getSku(), order.getQuantity());
-        return true;
+        synchronized (order) {
+            if (order.getStatus() == OrderStatus.CANCELLED) {
+                return false;
+            }
+            order.setStatus(OrderStatus.CANCELLED);
+            inventory.release(order.getSku(), order.getQuantity());
+            return true;
+        }
     }
 
     public Order getOrder(String orderId) {
```
