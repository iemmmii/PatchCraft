# PatchCraft Live DeepSeek Benchmark: AST `outline_file` + `SemanticPatchReviewer` + `$0` Replay

- **Measured At**: `2026-12-27T05:18:36.102014+00:00`
- **Exit Status**: `Submitted` | **Steps**: `7` | **Wall Time**: `9.432s`
- **Capabilities Verified**: `outline_file=True`, `semantic_review_approve=True`, `offline_replay_pass=True` (`1.555s`, `$0.00` API cost, SHA-256 matched=`True`)
- **KV-Cache Hit**: `84.8%` (`9,984` / `11,775` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`3` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/shipping/rates.py b/shipping/rates.py
index 3c94833..f0c06b0 100644
--- a/shipping/rates.py
+++ b/shipping/rates.py
@@ -136,8 +136,7 @@ class ShippingRateEngine:
         """
         if order_subtotal < 0 or weight_kg < 0:
             raise ValueError('Subtotal and weight must be non-negative')
-        # BUG 1: strict `>` misses exact 100.0 threshold; BUG 2: wrongly waives express fee!
-        if order_subtotal > self.FREE_SHIPPING_MIN_ORDER:
+        if not express and order_subtotal >= self.FREE_SHIPPING_MIN_ORDER:
             return 0.0
         if weight_kg <= 1.0:
             base = 5.0
```
