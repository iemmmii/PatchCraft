# PatchCraft Ablation Evaluation Report

| Profile | Description | Resolve Rate | Δ Resolve | Avg Steps | Avg Tokens | Δ Tokens | Cache Hit | Avg Cost ($) | P95 Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_baseline` | Upstream mini-swe-agent DefaultAgent (full history, no PatchCraft upgrades) | 5/5 (100.0%) | — | 6.2 | 10,019 | — | 75.1% | $0.0007 | 11.0 |
| `v3_full` | PatchCraftAgent (+ RepoMap, Output Externalizer, Hierarchical Compaction, Doom Loop, Subagent) | 5/5 (100.0%) | +0.0 pp | 3.8 | 5,450 | -45.6% | 71.5% | $0.0005 | 7.1 |
