# PatchCraft Live DeepSeek Benchmark: `create_file` + Atomic `apply_patch` + `ContextBudgetMonitor`

- **Measured At**: `2026-12-27T04:48:07.885355+00:00`
- **Exit Status**: `Submitted` | **Steps**: `12` | **Wall Time**: `16.16s`
- **Tools Verified**: `create_file=True`, `apply_patch=True`, `budget_status=True`
- **KV-Cache Hit**: `88.3%` (`27,392` / `31,017` prompt tokens) | **Cache Breaks**: `0`
- **Holdout Verification**: `PASS` (churn=`23` lines, disallowed_test_edits=`0`, security=`CLEAN`)

## Exported Unified Patch
```diff
diff --git a/billing/invoice.py b/billing/invoice.py
index cbf9444..6b56f9a 100644
--- a/billing/invoice.py
+++ b/billing/invoice.py
@@ -1,9 +1,14 @@
 from __future__ import annotations
 
+from decimal import Decimal
+
+from billing.rounding import round_cents_half_up
+
+
 def compute_invoice_total(unit_price: float, quantity: int, tax_rate: float = 0.0) -> float:
     """Compute invoice total rounded to 2 decimal places using half-up cent rounding."""
     if quantity < 0 or unit_price < 0 or tax_rate < 0:
         raise ValueError('Negative values are not allowed')
-    # BUG: binary float arithmetic + Python banker's round() causes 0.005 drift!
-    gross = unit_price * quantity * (1.0 + tax_rate)
-    return round(gross, 2)
+    # Exact decimal arithmetic avoids binary float drift (e.g. 0.1 * 3 -> 0.30000000000000004).
+    gross = Decimal(str(unit_price)) * Decimal(str(quantity)) * (Decimal('1') + Decimal(str(tax_rate)))
+    return round_cents_half_up(gross)
diff --git a/billing/rounding.py b/billing/rounding.py
new file mode 100644
index 0000000..5c08ae2
--- /dev/null
+++ b/billing/rounding.py
@@ -0,0 +1,12 @@
+from __future__ import annotations
+
+from decimal import Decimal, ROUND_HALF_UP
+
+
+def round_cents_half_up(value) -> float:
+    """Round a numeric value to 2 decimal places using half-up cent rounding.
+
+    Uses Decimal(str(value)) so that binary float artifacts (e.g. 2.675 stored
+    as 2.67499999999999982) do not leak into the rounding decision.
+    """
+    return float(Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
```
