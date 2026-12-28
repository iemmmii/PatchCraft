# PatchCraft Live DeepSeek Benchmark: Tree-sitter AST `call_graph` Multi-Hop Impact Repair + `$0` Replay

- **Measured At**: `2026-12-28T01:09:31.616370+00:00`
- **Exit Status**: `Submitted` | **Steps**: `8` | **Wall Time**: `10.424s`
- **Capabilities Verified**: `call_graph_used=True`, `two_hop_caller_traced=True`, `review_approve=True`, `offline_replay_pass=True` (`1.193s`, `$0.00`, SHA-256 matched=`True`), `regression_gate_pass=True`
- **KV-Cache Hit**: `87.4%` (`12,928` / `14,790` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`6` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/billing/rates.py b/billing/rates.py
index 217e53f..bd08baa 100644
--- a/billing/rates.py
+++ b/billing/rates.py
@@ -1,7 +1,7 @@
 from __future__ import annotations
 
-TAX_RATES_BPS = {'US': 800, 'UK': 2000}
+TAX_RATES_BPS = {'US': 800, 'UK': 2000, 'EU': 2000}
 
 def compute_tax_cents(subtotal_cents: int, region: str) -> int:
     bps = TAX_RATES_BPS.get(region, 0)
-    return int(subtotal_cents * bps / 10000)
+    return (subtotal_cents * bps + 5000) // 10000
diff --git a/billing/refund.py b/billing/refund.py
index 0906e23..954d3c8 100644
--- a/billing/refund.py
+++ b/billing/refund.py
@@ -5,5 +5,5 @@ from billing.rates import compute_tax_cents
 def calculate_refund_cents(subtotal_cents: int, region: str, *, include_tax: bool = True) -> int:
     if not include_tax:
         return subtotal_cents
-    tax = compute_tax_cents(subtotal_cents, 'US')
+    tax = compute_tax_cents(subtotal_cents, region)
     return subtotal_cents + tax
```
