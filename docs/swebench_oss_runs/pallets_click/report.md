# PatchCraft SWE-bench Evaluation Report — `pallets/click-real-prs`

- **Measured At**: `2027-01-02T03:41:21.191263+00:00` | **Model**: `deepseek/deepseek-chat` | **Instances**: `3`

## Profile Comparison
| Profile | Resolved | Resolve Rate | Avg Steps | Avg KV-Cache Hit | Avg Diff Lines | Total Cost ($) | Avg Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_baseline` | 0/3 | **0.0%** | 17.7 | 91.6% | 8.3 | $0.0064 | 18.88 |
| `v3_full` | 1/3 | **33.3%** | 20.0 | 92.7% | 14.7 | $0.0085 | 25.06 |

## Per-Instance Breakdown
| Instance | Profile | Status | Resolved | Failure Category | Steps | Cache Hit | Diff Lines | Security | Wall (s) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `pallets__click-pr3805` | `v0_baseline` | `LimitsExceeded` | **FAIL** | `step_limit` | 22 | 93.7% | 0 | `CLEAN` | 21.62 |
| `pallets__click-pr3578` | `v0_baseline` | `LimitsExceeded` | **FAIL** | `step_limit` | 22 | 93.4% | 0 | `CLEAN` | 16.36 |
| `pallets__click-pr3884` | `v0_baseline` | `Submitted` | **FAIL** | `test_regression_or_wrong_fix` | 9 | 87.6% | 25 | `CLEAN` | 18.64 |
| `pallets__click-pr3805` | `v3_full` | `Submitted` | **PASS** | `-` | 16 | 91.7% | 9 | `CLEAN` | 22.21 |
| `pallets__click-pr3578` | `v3_full` | `Submitted` | **FAIL** | `step_limit` | 22 | 93.3% | 2 | `CLEAN` | 29.95 |
| `pallets__click-pr3884` | `v3_full` | `LimitsExceeded` | **FAIL** | `step_limit` | 22 | 93.0% | 33 | `CLEAN` | 23.01 |
