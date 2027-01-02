# PatchCraft Live DeepSeek Benchmark: Static/LSP Diagnostics + Complexity + Patch Hygiene + `$0` Replay

- **Measured At**: `2027-01-02T02:38:42.567117+00:00`
- **Exit Status**: `Submitted` | **Steps**: `8` | **Wall Time**: `10.658s` | **Cache Grade**: `A`
- **Capabilities Verified**: `lint_used=True` (`post_clean=True`), `complexity_used=True` (`max_cc=4`), `hygiene_used=True` (`post_clean=True`), `review_approve=True`, `offline_replay_pass=True` (`1.102s`, `$0.00`, SHA-256 matched=`True`)
- **KV-Cache Hit**: `85.8%` (`11,008` / `12,829` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`17` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/ledger/accumulator.py b/ledger/accumulator.py
index 82972c3..f3d0e34 100644
--- a/ledger/accumulator.py
+++ b/ledger/accumulator.py
@@ -1,13 +1,12 @@
 from __future__ import annotations
-import math
 
-def record_entries(amounts: list[float], bucket: list[float] = []) -> list[float]:
+
+def record_entries(amounts: list[float], bucket: list[float] | None = None) -> list[float]:
+    if bucket is None:
+        bucket = []
     for amt in amounts:
-        try:
-            val = float(amt)
-            if val < 0:
-                raise ValueError('negative amount not allowed')
-            bucket.append(round(val, 2))
-        except:
-            continue
+        val = float(amt)
+        if val < 0:
+            raise ValueError('negative amount not allowed')
+        bucket.append(round(val, 2))
     return bucket
```
