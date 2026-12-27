# PatchCraft Live DeepSeek Benchmark: Structured `patchcraft-plan` + Zero Scope Drift + `$0` Replay

- **Measured At**: `2026-12-27T05:41:49.293938+00:00`
- **Exit Status**: `Submitted` | **Steps**: `8` | **Wall Time**: `13.772s`
- **Capabilities Verified**: `plan_set=True`, `plan_aligned=True`, `review_approve=True`, `offline_replay_pass=True` (`2.441s`, `$0.00`, SHA-256 matched=`True`)
- **KV-Cache Hit**: `84.4%` (`16,000` / `18,959` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`8` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/cache/stats.py b/cache/stats.py
index eb8f8dc..b9270d3 100644
--- a/cache/stats.py
+++ b/cache/stats.py
@@ -7,5 +7,7 @@ class CacheStats:
         self.evictions: int = 0
 
     def hit_rate_pct(self) -> float:
-        # BUG: ZeroDivisionError when hits + misses == 0!
-        return round((self.hits / (self.hits + self.misses)) * 100.0, 2)
+        total = self.hits + self.misses
+        if total == 0:
+            return 0.0
+        return round((self.hits / total) * 100.0, 2)
diff --git a/cache/store.py b/cache/store.py
index b69a1a7..8b90892 100644
--- a/cache/store.py
+++ b/cache/store.py
@@ -16,7 +16,7 @@ class BoundedLruCache:
             self.stats.misses += 1
             return None
         self.stats.hits += 1
-        # BUG: forgets to refresh LRU recency with move_to_end(key)!
+        self._items.move_to_end(key)
         return self._items[key]
 
     def put(self, key: str, value: object) -> None:
```
