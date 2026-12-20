# PatchCraft Ablation Evaluation Report

| Profile | Description | Resolve Rate | Δ Resolve | Avg Steps | Avg Tokens | Δ Tokens | Cache Hit | Avg Cost ($) | P95 Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_baseline` | Upstream mini-swe-agent DefaultAgent (full history, no PatchCraft upgrades) | 6/6 (100.0%) | — | 4.3 | 5,477 | — | 73.4% | $0.0005 | 7.0 |
| `v1_context` | + Output Externalization & KV-Cache Hierarchical Compaction | 6/6 (100.0%) | +0.0 pp | 4.3 | 5,516 | +0.7% | 73.7% | $0.0005 | 6.6 |
| `v2_codebase_guard` | + Adaptive PageRank RepoMap & Doom Loop Detector | 6/6 (100.0%) | +0.0 pp | 3.7 | 6,018 | +9.9% | 73.8% | $0.0005 | 5.5 |
| `v3_full` | + Read-Only Exploration Subagent & MCP Progressive Tool Search | 6/6 (100.0%) | +0.0 pp | 3.8 | 6,689 | +22.1% | 81.0% | $0.0004 | 5.3 |
