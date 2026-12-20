# PatchCraft Live DeepSeek Noisy-Log Failure Localization Proof

- **Measured At**: `2026-12-20T18:01:28.805304+00:00`
- **Model**: `deepseek/deepseek-chat` + `OutputExternalizer` + `FailureDiagnosticsParser` (AST symbol binding) + `PatchSecurityScanner`
- **Exit Status**: `Submitted` | **Steps**: `5` | **Wall Time**: `9.299s`
- **Externalized Giant Logs**: `1` | **Injected Structured AST Failure Locations**: `True`
- **KV-Cache Hit Rate**: `91.4%` | **Cache Breaks**: `0`
- **Diff Security Scan**: `CLEAN (0 findings)`
- **Holdout Verified**: `PASS` (Touched: `ledger/transfer.py`, Churn: `5` lines)

## Turn-by-Turn Commands
```text
cd . && pytest -s 2>&1 | tail -40
cd . && cat ledger/transfer.py ledger/accounts.py tests/test_transfer.py
cd . && patchcraft-edit ledger/transfer.py '{"old_str":"    # BUG: debits src wi
cd . && pytest -q 2>&1 | tail -5 && cat ledger/transfer.py
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
```
