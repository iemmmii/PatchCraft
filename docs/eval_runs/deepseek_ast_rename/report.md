# PatchCraft Live DeepSeek Benchmark: Tree-sitter AST `rename_symbol` Refactoring + `$0` Replay

- **Measured At**: `2026-12-27T06:19:02.224159+00:00`
- **Exit Status**: `Submitted` | **Steps**: `5` | **Wall Time**: `7.972s`
- **Capabilities Verified**: `dry_run_preview=True`, `ast_rename_applied=True`, `review_approve=True`, `offline_replay_pass=True` (`1.099s`, `$0.00`, SHA-256 matched=`True`)
- **KV-Cache Hit**: `71.8%` (`5,504` / `7,666` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`10` lines across 3 files, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/orders/audit.py b/orders/audit.py
index 057ef64..6353fcd 100644
--- a/orders/audit.py
+++ b/orders/audit.py
@@ -1,8 +1,8 @@
 from __future__ import annotations
 
-from orders.fees import compute_fee
+from orders.fees import calculate_service_fee
 
 AUDIT_TAG = 'compute_fee'
 
 def build_fee_record(amount: float) -> dict[str, object]:
-    return {'tag': AUDIT_TAG, 'fee': compute_fee(amount)}
+    return {'tag': AUDIT_TAG, 'fee': calculate_service_fee(amount)}
diff --git a/orders/checkout.py b/orders/checkout.py
index b2728ca..6025a25 100644
--- a/orders/checkout.py
+++ b/orders/checkout.py
@@ -1,7 +1,7 @@
 from __future__ import annotations
 
-from orders.fees import compute_fee, compute_fee_legacy
+from orders.fees import calculate_service_fee, compute_fee_legacy
 
 def checkout_total(subtotal: float, *, legacy: bool = False) -> float:
-    fee = compute_fee_legacy(subtotal) if legacy else compute_fee(subtotal)
+    fee = compute_fee_legacy(subtotal) if legacy else calculate_service_fee(subtotal)
     return round(subtotal + fee, 2)
diff --git a/orders/fees.py b/orders/fees.py
index e01b22e..e0f803a 100644
--- a/orders/fees.py
+++ b/orders/fees.py
@@ -1,7 +1,7 @@
 from __future__ import annotations
 
 # compute_fee historical note: keep compute_fee_legacy for v1 clients
-def compute_fee(amount: float) -> float:
+def calculate_service_fee(amount: float) -> float:
     return round(amount * 0.03, 2)
 
 def compute_fee_legacy(amount: float) -> float:
```
