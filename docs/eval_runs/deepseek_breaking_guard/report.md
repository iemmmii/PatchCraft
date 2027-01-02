# PatchCraft Live DeepSeek Benchmark: Git Churn Risk + AST API Breaking-Change Guard + `$0` Replay

- **Measured At**: `2027-01-02T02:04:52.269866+00:00`
- **Exit Status**: `Submitted` | **Steps**: `5` | **Wall Time**: `7.686s` | **Cache Grade**: `C`
- **Capabilities Verified**: `churn_risk_used=True`, `breaking_guard_clean=True` (`compatible_evolutions=1`), `review_approve=True`, `offline_replay_pass=True` (`0.913s`, `$0.00`, SHA-256 matched=`True`)
- **KV-Cache Hit**: `74.5%` (`4,992` / `6,705` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`5` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/pricing/quote.py b/pricing/quote.py
index 1b8eea9..62abc63 100644
--- a/pricing/quote.py
+++ b/pricing/quote.py
@@ -1,6 +1,7 @@
 from __future__ import annotations
 
-def build_quote(subtotal: float, tax_rate: float) -> float:
+def build_quote(subtotal: float, tax_rate: float, discount_pct: float = 0.0) -> float:
     if subtotal < 0:
         raise ValueError('subtotal must be non-negative')
-    return round(subtotal * (1.0 + tax_rate), 2)
+    discounted = subtotal * (1.0 - discount_pct / 100.0)
+    return round(discounted * (1.0 + tax_rate), 2)
```
