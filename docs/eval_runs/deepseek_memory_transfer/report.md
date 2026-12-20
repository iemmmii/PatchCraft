# PatchCraft Live DeepSeek Cross-Task Episodic Memory Transfer & Trajectory Profile

- **Measured At**: `2026-12-20T16:52:59.321220+00:00`
- **Model**: `deepseek/deepseek-chat` + `EpisodicMemoryStore` (BM25) + `TrajectoryAnalyzer`
- **Lessons Distilled**: after Ep 1 = `1`, after Ep 2 = `2`

| Episode | Mode | Recalled Memory | Exit | Steps | Wall Time | Prompt Tokens | KV-Cache Hit | Cache Breaks | Holdout Verified |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ep 1 (`round_cents`) | Cold Start (empty store) | `0` chars | `Submitted` | 4 | `4.526s` | 4,143 | `64.9%` | `0` | `PASS` |
| Ep 2 (`compute_tax`) | Warm BM25 Recall | `262` chars | `Submitted` | 4 | `4.606s` | 4,110 | `68.5%` | `0` | `PASS` |

## Recalled `<episodic_memory>` Injected into Episode 2 Static Prefix
```text
<episodic_memory>
Relevant lessons recalled from previous verified runs:
1. [SOLVED] (billing-service) Fix `round_cents` in `billing/money.py` so it uses Decimal `ROUND_HALF_UP` to `Decimal('0.01')`. Verify `tests/test_billing.py::test_round_c
</episodic_memory>
```
