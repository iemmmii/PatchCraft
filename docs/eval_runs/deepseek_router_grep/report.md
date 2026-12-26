# PatchCraft Live DeepSeek Benchmark: AST-Aware `patchcraft-grep` + `CostAwareModelRouter`

- **Measured At**: `2026-12-26T07:03:40.071127+00:00`
- **Exit Status**: `Submitted` | **Steps**: `11` | **Wall Time**: `11.718s`
- **KV-Cache Hit**: `85.4%` (`14,592` / `17,092` prompt tokens) | **Cache Breaks**: `0`
- **Model Routing (`adaptive_turn`)**: `fast_turns=3`, `primary_turns=8`, `fast_share=27.3%`
- **Holdout Verification**: `PASS` (churn=`6` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Routing Decisions
```json
[
  {
    "turn_index": 1,
    "tier": "fast",
    "reason": "initial_discovery_turn",
    "context_chars": 879
  },
  {
    "turn_index": 2,
    "tier": "fast",
    "reason": "clean_readonly_navigation",
    "context_chars": 1398
  },
  {
    "turn_index": 3,
    "tier": "fast",
    "reason": "clean_readonly_navigation",
    "context_chars": 2254
  },
  {
    "turn_index": 4,
    "tier": "primary",
    "reason": "error_or_guard_escalation",
    "context_chars": 3500
  },
  {
    "turn_index": 5,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 3617
  },
  {
    "turn_index": 6,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 3760
  },
  {
    "turn_index": 7,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 4329
  },
  {
    "turn_index": 8,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 4460
  },
  {
    "turn_index": 9,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 4505
  },
  {
    "turn_index": 10,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 4648
  },
  {
    "turn_index": 11,
    "tier": "primary",
    "reason": "sticky_primary_after_escalation",
    "context_chars": 4693
  }
]
```

## Exported Unified Patch
```diff
diff --git a/coord/locks.py b/coord/locks.py
index ae53931..3557633 100644
--- a/coord/locks.py
+++ b/coord/locks.py
@@ -73,9 +73,9 @@ class LeaseCoordinator:
         cur = self._leases.get(key)
         if cur is None:
             return False
-        # BUG: checks only owner OR token instead of BOTH owner AND fence_token,
-        # allowing a stale zombie owner to delete a newer lease!
-        if cur.owner != owner and cur.fence_token != fence_token:
+        # A release is only valid when BOTH the owner and the fence token match;
+        # otherwise a stale zombie owner could delete a newer lease.
+        if cur.owner != owner or cur.fence_token != fence_token:
             raise LeaseFenceError(f'ERR_LEASE_FENCE_MISMATCH: expected={cur.owner}#{cur.fence_token}')
         del self._leases[key]
         return True
```
