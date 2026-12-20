## Fix OrderProcessor & InventoryService Java 17 Concurrency & Idempotency Bugs

### Summary of Changes
- **Modified Files**: `2` | **Diff Churn**: `+44 / -16` (`60` lines)
- **Diff Security Scan**: `CLEAN (0 findings)`
- **Holdout Verification**: `PASS` (`javac + java OrderProcessorHoldoutTest (16 threads)`)
- **Agent Telemetry**: `5` steps | KV-Cache Hit `72.8%` | Cost `$0.00113`

| File | Churn | AST Symbols Touched |
| :--- | :---: | :--- |
| `src/com/shop/InventoryService.java` | `+16/-8` | `reserve`, `release` |
| `src/com/shop/OrderProcessor.java` | `+28/-8` | `createOrder`, `cancelOrder`, `getOrder` |

_Generated automatically by PatchCraft (`patchcraft pr-summary`)._