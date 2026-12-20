# PatchCraft Live DeepSeek Best-of-N + Holdout Verification Report

- **Measured At**: `2026-12-20T10:46:28.752162+00:00`
- **Model**: `deepseek/deepseek-chat` (2 parallel isolated Git Worktrees)
- **Wall Time**: `22.185s` | **Overall Resolved (Hidden Holdout Tests)**: `True`
- **Selected Winner**: `direct_surgical`

| Candidate Strategy | Exit Status | Steps | Holdout Resolved | Patch Clean | Diff Churn (lines) | Ranking Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_surgical` | `Submitted` | 3 | PASS | True | 18 | **10080.5** |
| `edge_case_audit` | `Submitted` | 7 | PASS | True | 27 | **10069.5** |
