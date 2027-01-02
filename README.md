# PatchCraft — Autonomous Software Engineering Agent Engine

**PatchCraft** is an autonomous coding & bug-fixing Agent engine built on top of [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) (`v3.1.0`, preserved untouched under `src/minisweagent/` as the pure **Baseline v0** control group).

It is designed as **Project 1 (Python Agent Execution Kernel)** of a dual-project engineering suite, cleanly decoupled via shared JSON Schema contracts (`contracts/`) from **CraftRuntime** (**Project 2**, Java 17 + Spring Boot 3 distributed orchestrator, Docker Warm Pool, Event Sourcing, HITL approval, and LLM Gateway).

---

## Core Engineering Highlights (`src/patchcraft/`)

| Layer | Module | Engineering Problem Solved |
| :--- | :--- | :--- |
| **Cross-Language Contracts** | `contracts/` & `patchcraft/contracts/` | Strict Draft 2020-12 JSON Schemas (`TaskCommand`, `AgentEvent`, `CheckpointState`, `VerificationReport`) + OpenAI-compatible LLM Proxy header contract shared with **CraftRuntime** (`6/6` SHA-256 parity across repos). |
| **Event Sourcing & Durable Resume** | `sinks/`, `checkpoint/`, `agents/patchcraft_agent.py` | Strictly monotonic `seq_id` event stream (`JsonlEventSink`, SSE `Last-Event-ID` compatible), atomic pure-JSON `CheckpointState` snapshots, and stateless cross-worker `resume_from_checkpoint()`. |
| **Warm Pool & Git Worktree Isolation** | `environments/attachable_docker.py`, `environments/worktree.py` | Attaches to pre-allocated external Docker containers (`attach(container_id)`) without destroying pool-owned containers, plus `GitWorktreeManager` for concurrent isolated worktrees and clean `git diff` patch export. |
| **Policy Guard & Stateless HITL** | `policy/guard.py` | Hardened `CommandPolicyGuard` v2 enforcing `DENY` / `REQUIRE_APPROVAL` rules on risky commands, quote-split obfuscation (`r'm'`), cloud IMDS SSRF (`169.254.169.254`/`metadata.google.internal`), encoded/script secret exfiltration (`base64`/Python/Node), and protected paths; suspends with `WAITING_APPROVAL` checkpoint to release worker threads immediately until human review. |
| **Context Engineering** | `context/externalizer.py`, `context/hierarchical.py`, `context/budget_monitor.py` | Externalizes oversized tool logs (`>4000` chars / `>120` lines) with Python/Java error highlights + `sed -n` pointers; KV-Cache friendly hierarchical compaction preserving static prefix & rolling verbatim recent turns; proactive `ContextBudgetMonitor` (`patchcraft-status` / `patchcraft stats` CLI) appending `[BUDGET ADVISORY]` strictly to tail observations (zero prefix KV-Cache break). |
| **Codebase Awareness, LSP Diagnostics, Complexity & Guardrails** | `codebase/repo_map.py`, `codebase/call_graph.py`, `codebase/churn_risk.py`, `codebase/complexity.py`, `codebase/lsp_diagnostics.py`, `codebase/test_discovery.py`, `codebase/treesitter_extractor.py`, `guards/doom_loop.py`, `guards/submission.py`, `guards/breaking_changes.py`, `guards/patch_hygiene.py` | Aider-inspired PageRank structural `<repo_map>` powered by real **Tree-sitter AST** (**Python, Java, TypeScript/TSX**) + **Go** extractor with graceful fallback & Issue-mention boost; multi-language project test runner auto-discovery `ProjectTestDiscoverer` (`patchcraft discover-tests` for Python/Java/TS/Go), multi-hop AST call-graph explorer `AstCallGraphAnalyzer`, Bugspots-style `GitChurnRiskAnalyzer`, AST cyclomatic/cognitive complexity analyzer `CodeComplexityAnalyzer`, real **LSP JSON-RPC 2.0 `Content-Length` stdio client & multi-backend static diagnostics engine** `LspDiagnosticsClient` & `StaticDiagnosticsEngine` (incl. JDK 17 `javac -Xlint:all`), `PatchHygieneChecker`, `ApiBreakingChangeDetector`, **hard-failing `SubmissionGuard` (`SubmissionGuardFailed` — never bypassed on retry exhaustion, validator errors, or missing workspaces)**, and **exact + near-duplicate (`NEAR_DUPLICATE_COMMAND`) `DoomLoopDetector` & pre-execution circuit breaker** (auto-resetting streak after mutating edits). |
| **Subagent & Real MCP JSON-RPC 2.0** | `subagent/explorer.py`, `mcp/tool_search.py`, `mcp/jsonrpc_client.py`, `mcp/stdio_server.py` | Read-only isolated exploration subagents (sync & parallel); real **JSON-RPC 2.0 MCP Client & Server** (`StdioMcpClient` / `HttpMcpClient` / `PatchCraftMcpServer`) + BM25 `ToolSearchRegistry` progressive schema disclosure wired directly into `PatchCraftAgent`. |
| **Safe Editing, AST Refactoring, Conflict Analysis & Self-Review** | `tools/editor.py`, `tools/renamer.py`, `tools/patch_conflict.py`, `guards/patch_reviewer.py`, `guards/patch_security.py`, `codebase/symbol_reader.py` | Unique-match `str_replace`, safe `create_file`, pure-Python atomic multi-file `apply_unified_diff`, atomic `apply_batch` with **IDE-grade edit-time semantic lint & optional live LSP advisories (`[SEMANTIC LINT ADVISORY]`)**, Tree-sitter AST multi-file `AstSymbolRenamer` (`rename_symbol` / `patchcraft-rename-symbol` with auto Git snapshot & syntax rollback), multi-patch overlap & 3-way git apply verifier `PatchConflictAnalyzer` (`patchcraft check-conflicts`), compact Tree-sitter `outline_file`, AST-aware `SemanticPatchReviewer`, diff-only `PatchSecurityScanner`, and zero-latency multi-language syntax diagnostics. |
| **Ablation, SWE-bench Lite Runner, Holdout Verifier, Replay & Eval Audit** | `eval/runner.py`, `eval/swebench_adapter.py`, `eval/verifier.py`, `eval/replay_harness.py`, `eval/comparator.py`, `eval/regression_gate.py`, `eval/bottleneck.py`, `eval/dashboard.py`, `eval/suite_audit.py`, `agents/plan_manager.py`, `agents/best_of_n.py`, `agents/model_router.py`, `eval/leaderboard.py` | Built-in `v0_baseline -> v3_full` ablation runner, standard **SWE-bench / SWE-bench Lite local-worktree evaluation runner `SweBenchLiteRunner` (`patchcraft eval-swebench` CLI + official `predictions.jsonl`)**, `HoldoutPatchVerifier`, deterministic `$0` offline `TrajectoryReplayVerifier` (`patchcraft replay`), A/B `RunComparator` (`patchcraft diff-runs`), policy-driven `TrajectoryRegressionGate` (`patchcraft check-regression`), per-turn token/cache-grade `TrajectoryBottleneckAnalyzer` (`patchcraft profile-run`), self-contained HTML `EvalDashboardGenerator` (`patchcraft eval-dashboard`), `EvalSuiteAuditor` (`patchcraft audit-evals --strict`, **16/16 PASS**), KV-Cache-safe `PatchPlanManager`, parallel `BestOfNSolver`, dual-tier `CostAwareModelRouter`, and `EvalLeaderboardAggregator` (**16/16 PASS**, avg **81.5%** KV-Cache). |

---

## Project Layout

```text
PatchCraft/
├── contracts/                      # Shared JSON Schemas & LLM Proxy spec for CraftRuntime
├── src/
│   ├── minisweagent/               # Upstream mini-swe-agent v3.1.0 (pure Baseline v0)
│   └── patchcraft/                 # PatchCraft engineering engine
│       ├── agents/                 # PatchCraftAgent, PatchPlanManager (`patchcraft-plan` / scope-drift check), CostAwareModelRouter & parallel BestOfNSolver
│       ├── checkpoint/             # Atomic CheckpointStore
│       ├── cli/                    # `patchcraft` Typer CLI (repomap, dep-graph, call-graph, churn-risk, check-complexity, check-hygiene, lint, discover-tests, grep, outline, read-symbol, rename-symbol, check-conflicts, check-breaking, select-tests, parse-errors, review-patch, scan-patch, pr-summary, tools-schema, export-swebench, eval-swebench, eval-report, audit-evals, eval-dashboard, diff-runs, check-regression, profile-run, memory-manage, replay, inspect, stats, doctor, verify-patch, worker, mcp-server)
│       ├── codebase/               # Zero-cycle Tree-sitter Python/Java/TS + Go PageRank RepoMap (incl. Java `@Transactional` & repo-write/self-invocation summary), models.py, AstDependencyGraphAnalyzer (Tarjan SCC), AstCallGraphAnalyzer, GitChurnRiskAnalyzer, CodeComplexityAnalyzer, LspDiagnosticsClient & StaticDiagnosticsEngine (real stdio JSON-RPC 2.0 LSP + JDK 17 javac), ProjectTestDiscoverer, symbol/ref search & AST-aware grep, SymbolContextReader, FailureDiagnosticsParser, AST AffectedTestSelector & diagnostics
│       ├── config/                 # DeepSeek YAML configuration
│       ├── context/                # OutputExternalizer, HierarchicalContextManager & KV-Cache-safe ContextBudgetMonitor
│       ├── contracts/              # Pydantic v2 models (`TaskCommand`, `AgentEvent`, `CheckpointState`, `VerificationReportPayload`) validated against contracts/*.schema.json
│       ├── environments/           # AttachableDockerEnvironment & patch_export.py (isolated temp-index diff against fixed base_commit capturing untracked/delete/rename/binary/in-task commits), LocalWorkspaceEnvironment (process-tree timeout termination) & GitWorktreeManager
│       ├── eval/                   # AblationEvalRunner, SweBenchLiteRunner, live_oss_swebench, wave25_blackbox_e2e (Wave 2.5C formal black-box V1->Review->V2->0-LLM VERIFY->Accept showcase), spring_autonomy_ablation (Wave 2.5B L1/L2/L3 autonomy ablation), spring_commerce_fixture (Spring Boot 3.3.5 dual AOP proxy 16-thread + MySQL profile fixture), bench_workspace_fingerprint (4-tier 100..50K fingerprint benchmark), golden_spring_multitx_e2e & golden_order_cancel_e2e, HoldoutPatchVerifier, TrajectoryReplayVerifier ($0 replay), RunComparator (`diff-runs`), TrajectoryRegressionGate (`check-regression`), TrajectoryBottleneckAnalyzer (`profile-run`), EvalDashboardGenerator (`eval-dashboard`), EvalSuiteAuditor (`audit-evals`), TrajectoryAnalyzer (JSONL/NDJSON), PrReportGenerator & live DeepSeek benches (lazy-loaded via PEP 562 `__getattr__`)
│       ├── guards/                 # DoomLoopDetector (exact + near-duplicate circuit breaker & duration-normalized signatures), WorkspaceChangeTracker & FeedbackReplanAdvisor v2 (immutable base_commit, monotonic workspace_revision, `(workspace_revision, check_kind)` attribution, 7 actionable replan recommendations & causal `ReplanTransition` records persisted in `CheckpointState`), hard-failing SubmissionGuard, SemanticPatchReviewer, ApiBreakingChangeDetector, PatchHygieneChecker & diff-only PatchSecurityScanner
│       ├── mcp/                    # Real JSON-RPC 2.0 Stdio/HTTP MCP Client, PatchCraftMcpServer & ToolSearchRegistry
│       ├── memory/                 # BM25 cross-task EpisodicMemoryStore (dedup, prune, export/import bundle CLI) & trajectory lesson distillation
│       ├── policy/                 # Hardened CommandPolicyGuard v2 (quote-evasion, cloud IMDS & script secret-exfil defense) & ApprovalRequired
│       ├── sinks/                  # EventSink, JsonlEventSink & RedisStreamEventSink
│       ├── subagent/               # Read-only ExplorationSubagentRunner
│       ├── tools/                  # StructuredFileEditor (unique match + create_file + atomic apply_unified_diff + apply_batch + rollback), AstSymbolRenamer, PatchConflictAnalyzer (`check-conflicts`), NativeToolSchemaRegistry & pure-Git WorkspaceSnapshotManager
│       ├── verification/           # Core runtime verification primitives (`HoldoutPatchVerifier`, `is_test_path`, `parse_diff_stats`) cleanly decoupled from offline `patchcraft.eval` (0 runtime->eval imports)
│       └── worker/                 # Stateless PatchCraftRedisWorker + verifier_hook.py (zero-LLM pinned `CommandType.VERIFY`, `command_id` duplicate-delivery fencing, `env.config.cwd` detached-worktree isolation, `DockerContainerVerificationRunner` hardened flags + timeout `docker rm -f` cleanup + F39 fail-closed guard, same-second `.pyc` bytecode invalidation after `git apply`, atomic Redis Lua ownership renew/ack, immutable base_commit, VerificationReportPayload contract emission, and strict BASELINE_ALREADY_PASSING / ENV_ERROR / REGRESSION_FAILED / ALREADY_RESOLVED distinction)
├── Dockerfile                      # Production Python 3.12-slim distributed worker image (optional INSTALL_DOCKER_CLI arg)
└── tests/patchcraft/               # 162 deterministic unit, fault-acceptance (F01-F55) & architecture-guard tests (dual-shell verified under real GNU Bash 69.05s + Windows fallback shell)
```

---

## Quick Start

### 1. Run Unit & Contract Compliance Tests (No API Key Required)

```powershell
$env:PYTHONPATH = "src"
$env:MSWEA_SILENT_STARTUP = "1"
pytest -v tests/patchcraft
```

### 2. Use the `patchcraft` CLI

```powershell
# Inspect version and active Tree-sitter grammar backends
.\.venv\Scripts\patchcraft version

# Generate a PageRank <repo_map> for any Python/Java/TypeScript/Go repository
.\.venv\Scripts\patchcraft repomap . --query "CheckpointState"

# Start PatchCraft's built-in JSON-RPC 2.0 MCP Server over stdio
.\.venv\Scripts\patchcraft mcp-server --repo .

# Start a stateless Redis Stream worker connected to CraftRuntime
.\.venv\Scripts\patchcraft worker --redis-url redis://localhost:6379/0 --control-plane-url http://localhost:8080
```

### 3. Configure DeepSeek API & Run Live Smoke Test

```powershell
# 1. Copy template and add your DEEPSEEK_API_KEY (gitignored)
Copy-Item .env.example .env

# 2. Install runtime + Tree-sitter dependencies in .venv
.\.venv\Scripts\pip install -e ".[treesitter]"

# 3. Run a live Docker sandbox smoke task
.\.venv\Scripts\python -m patchcraft.cli.run_deepseek_smoke --task "Inspect /workspace and summarize repository layout"
```

---

## Live DeepSeek 4-Profile Ablation Results (`docs/eval_runs/deepseek_4profile/`)

Evaluated live on **DeepSeek (`deepseek-chat`)** across a 6-task Python + Java 17 multi-file benchmark (including 25–30 file multi-module repositories and a blind-symptom noisy-log CI failure):

| Profile | Description | Resolve Rate | Avg Steps | Avg Tokens | Cache Hit | Avg Cost ($) | P95 Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_baseline` | Upstream `mini-swe-agent` `DefaultAgent` (full history) | 6/6 (100.0%) | 4.3 | 5,477 | 73.4% | $0.0005 | 7.0 |
| `v1_context` | `+ Output Externalization & KV-Cache Hierarchical Compaction` | 6/6 (100.0%) | 4.3 | 5,516 | 73.7% | $0.0005 | 6.6 |
| `v2_codebase_guard` | `+ Adaptive PageRank RepoMap & Doom Loop Detector` | 6/6 (100.0%) | **3.7** | 6,018 | 73.8% | $0.0005 | 5.5 |
| `v3_full` | `+ Read-Only Exploration Subagent & MCP Tool Search` | **6/6 (100.0%)** | **3.8** | 6,689 | **81.0% (+7.6 pp)** | **$0.0004 (-20%)** | **5.3 (-24.3%)** |

> **Key Engineering Finding**: On multi-module repos, static `<repo_map>` adds modest prompt prefix tokens, yet **real dollar cost drops 20% and P95 latency drops 24.3%** because prefix-cache-friendly design lifts DeepSeek KV-Cache hit rate to **81.0%** (up to 90% on 30-file repos) while reducing exploration turns and externalizing 25KB+ failing test logs.

Reproduce anytime via:

```powershell
.\.venv\Scripts\python -m patchcraft.eval.live_deepseek_bench --output-dir docs/eval_runs/deepseek_4profile
```

### Live DeepSeek Parallel Best-of-N & Real Java 17 Concurrency Repair (`docs/eval_runs/`)

| Benchmark | Model & Capabilities | Wall Time | Result (Hidden Holdout Tests) | Key Metrics |
| :--- | :--- | :---: | :---: | :--- |
| **Python Best-of-N Parallel Worktrees** (`deepseek_best_of_n/`) | `deepseek-chat` x 2 concurrent Git Worktrees + `HoldoutPatchVerifier` | `22.185s` | **PASS** (0 test edits) | `direct_surgical` won on minimal churn (`18` lines / `3` steps vs `27` lines / `7` steps) |
| **Java 17 Multi-File Concurrency Repair** (`deepseek_java17_repair/`) | `deepseek-chat` + Tree-sitter Java `<repo_map>` (`1,112` chars) + `SubmissionGuard` + `EpisodicMemoryStore` + real JDK 17 `javac`/`java` | `13.272s` | **PASS** (16-thread race & double-cancel holdout, 0 test edits) | `Submitted` in `5` steps, `72.8%` KV-Cache hit, `60`-line clean unified diff across `InventoryService.java` & `OrderProcessor.java`, `1` lesson distilled |
| **Cross-Task Episodic Memory Transfer** (`deepseek_memory_transfer/`) | `deepseek-chat` + BM25 `EpisodicMemoryStore` + `TrajectoryAnalyzer` (Cold Start -> Warm Recall) | `4.5s` / `4.6s` | **PASS** (Ep 1 & Ep 2 Holdout Verified, 0 test edits) | Ep 2 recalled `262` chars static `<episodic_memory>`, lifted KV-Cache hit `64.9% -> 68.5%` with **`0` Cache Breaks** |
| **Atomic Multi-File Batch Edit + AST Test Selector** (`deepseek_batch_selector/`) | `deepseek-chat` + `patchcraft-apply-batch` + `patchcraft-select-tests` + `TrajectoryAnalyzer` | `4.805s` | **PASS** (2-file atomic commit, 0 test edits) | `Submitted` in `5` steps, `84.8%` KV-Cache hit (`0` Cache Breaks), `8`-line surgical diff, skipped unrelated tests via AST graph |
| **Noisy-Log Failure Localization + Diff Security** (`deepseek_failure_localization/`) | `deepseek-chat` + `OutputExternalizer` + `FailureDiagnosticsParser` (AST binding) + `PatchSecurityScanner` | `9.299s` | **PASS** (0 test edits, `CLEAN` security scan) | `Submitted` in `5` steps, **`91.4%` KV-Cache hit (`0` Cache Breaks)**, auto-injected AST `[STRUCTURED FAILURE LOCATIONS]` even under `\| tail -40` masked exit code |
| **Native OpenAI Function Calling** (`deepseek_native_tools/`) | `deepseek-chat` + `NativeToolSchemaRegistry` (Draft 2020-12 `tools=[...]` -> `read_symbol` / `edit_file` / `select_affected_tests`) | `9.460s` | **PASS** (0 test edits, 6-line minimal diff) | **`89.5%` KV-Cache hit**, zero shell-command syntax prompting — dispatched strictly via validated native JSON `tool_calls` |
| **AST-Aware `patchcraft-grep` + `CostAwareModelRouter`** (`deepseek_router_grep/`) | `deepseek-chat` + `patchcraft-grep` (error-code -> Tree-sitter symbol) + `CostAwareModelRouter(mode="adaptive_turn")` | `11.718s` | **PASS** (hidden fence-token holdout, 0 test edits, `CLEAN` security) | **`85.4%` KV-Cache hit (`0` Cache Breaks)**, `fast_turns=3` (discovery/nav) -> auto `error_or_guard_escalation` to `primary_turns=8`, 6-line minimal diff |
| **`create_file` + Atomic `apply_patch` + `ContextBudgetMonitor`** (`deepseek_patch_and_create/`) | `deepseek-chat` + `patchcraft-create-file` + atomic `patchcraft-apply-patch` + `patchcraft-status` | `16.160s` | **PASS** (hidden decimal rounding holdout, 0 test edits, `CLEAN` security) | **`88.3%` KV-Cache hit (`0` Cache Breaks)**, `23`-line multi-file diff (`billing/rounding.py` + `billing/invoice.py`) |
| **AST `outline_file` + `SemanticPatchReviewer` + `$0` Replay** (`deepseek_outline_review/`) | `deepseek-chat` + `patchcraft-outline` + `patchcraft-read-symbol` + `patchcraft-review` + offline `TrajectoryReplayVerifier` | `9.432s` | **PASS** (hidden shipping tier holdout, 0 test edits, `CLEAN` security) | **`84.8%` KV-Cache hit (`0` Cache Breaks)**, `3`-line surgical diff in `7` steps, `$0.00` offline replay (`1.555s`) SHA-256 100% matched |
| **Structured `patchcraft-plan` + Zero Scope Drift + `$0` Replay** (`deepseek_plan_mode/`) | `deepseek-chat` + `patchcraft-plan` (`set`/`check`) + atomic `patchcraft-apply-batch` + `patchcraft-review` + offline `TrajectoryReplayVerifier` | `13.772s` | **PASS** (hidden LRU+hit-rate holdout, 0 test edits, `CLEAN` security) | **`84.4%` KV-Cache hit (`0` Cache Breaks)**, `8`-line 2-file diff (`0` scope drift) in `8` steps, `$0.00` offline replay SHA-256 100% matched |
| **Tree-sitter AST `rename_symbol` Refactor + `$0` Replay** (`deepseek_ast_rename/`) | `deepseek-chat` + `patchcraft-rename-symbol` (`dry_run` + apply) + `patchcraft-review` + offline `TrajectoryReplayVerifier` | `7.972s` | **PASS** (hidden holdout, 0 test edits, `CLEAN` security) | **`71.8%` KV-Cache hit (`0` Cache Breaks)**, `10`-line 3-file surgical refactor (`compute_fee` -> `calculate_service_fee`, preserving `compute_fee_legacy`, comments & `'compute_fee'` string literal) in `5` steps, `$0.00` offline replay (`1.099s`) SHA-256 100% matched |
| **Tree-sitter AST `call_graph` Multi-Hop Repair + `$0` Replay** (`deepseek_call_graph/`) | `deepseek-chat` + `patchcraft-call-graph` (2-hop callers) + `patchcraft-apply-batch` + `patchcraft-review` + `TrajectoryReplayVerifier` + `TrajectoryRegressionGate` | `10.424s` | **PASS** (hidden regional tax/refund holdout, 0 test edits, `CLEAN` security) | **`87.4%` KV-Cache hit (`0` Cache Breaks)**, `6`-line 2-file surgical fix (`billing/rates.py` + `billing/refund.py`) in `8` steps, `$0.00` offline replay (`1.193s`) SHA-256 100% matched |
| **Git Churn Risk + AST API Breaking-Change Guard + `$0` Replay** (`deepseek_breaking_guard/`) | `deepseek-chat` + `patchcraft-churn-risk` + `patchcraft-edit` + `patchcraft-check-breaking` + `patchcraft-review` + `TrajectoryReplayVerifier` + `TrajectoryBottleneckAnalyzer` | `7.686s` | **PASS** (hidden legacy compat & discount holdout, 0 test edits, `CLEAN` security) | **`74.5%` KV-Cache hit (`0` Cache Breaks)**, `5`-line backwards-compatible evolution (`compatible_evolutions=1`) in `5` steps, `$0.00` offline replay (`0.913s`) SHA-256 100% matched |
| **Static/LSP Semantic Diagnostics + Complexity + Patch Hygiene + `$0` Replay** (`deepseek_lsp_lint/`) | `deepseek-chat` + `patchcraft-lint` + `patchcraft-complexity` + edit-time semantic lint + `patchcraft-hygiene` + `patchcraft-review` + `TrajectoryReplayVerifier` | `10.658s` | **PASS** (hidden default-bucket isolation & strict `ValueError` holdout, 0 test edits, `CLEAN` security) | **`85.8%` KV-Cache hit (`0` Cache Breaks, Grade `A`)**, `17`-line clean fix (`max_cc=4`, `post_lint_clean=True`, `post_hygiene_clean=True`) in `8` steps, `$0.00` offline replay (`1.102s`) SHA-256 100% matched, **16/16 Eval CI Gate, Strict Integrity Audit & HTML Dashboard PASS (avg 81.5% KV-Cache)** |

### Real Open-Source Repository SWE-bench Ablation (`docs/swebench_oss_runs/pallets_click/`)

To complement the 16 deterministic regression suites with genuinely hard, baseline-failing upstream bugs, `patchcraft.eval.live_oss_swebench` clones real upstream `pallets/click` and evaluates 3 genuine historical PRs (`#3805`, `#3578`, `#3884`) against their real upstream regression `test_patch` diffs in isolated Git worktrees (zero test edits permitted):

| Profile | Resolved | Resolve Rate | Avg Steps | Avg KV-Cache Hit | Total Cost ($) | Key Behavioral Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v0_baseline` (`mini-swe-agent`) | `0/3` | `0.0%` | `17.7` | `91.6%` | `$0.0064` | Got trapped in a 20-step incremental `python -c` probe loop on PR `#3805` (`0` diff lines) and hit `step_limit` on PR `#3578` |
| `v3_full` (`PatchCraftAgent`) | **`1/3`** | **`33.3%`** | `20.0` | **`92.7%`** | `$0.0085` | **Near-Duplicate DoomLoop Circuit Breaker** broke the incremental probe loop on PR `#3805` at step 4 -> switched to `patchcraft-edit`, passed real upstream `tests/test_utils/test_sentinel.py` in 16 steps (`9`-line diff, `CLEAN` security); honest failure breakdown archived for `#3578` & `#3884` |

### Wave 2.5B L1 / L2 / L3 Autonomous Prompt Ablation & F51–F52 (`docs/swebench_oss_runs/wave25_l1_l2_l3_autonomy/`)

Evaluated live on **Spring Boot 3.3.5** with two distinct Spring AOP `@Transactional` proxy beans (`podACancelService` & `podBCancelService`, `AopUtils.isAopProxy`), strict `CyclicBarrier`, 16-thread same-order race, 16-thread shared-SKU sum, and `REQUIRES_NEW` rollback verification (identical `base_commit`, model `deepseek-chat`, temperature `0.0`):

| Level | Prompt Information | Verified Pass | Steps | KV-Cache | Cost ($) | Wall (s) | Replan Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `L1_detailed` | Files + JPQL + `@Transactional` instructions | **PASS** | `21` | `93.3%` | `$0.004872` | `97.17s` | First-Pass Success |
| `L2_root_cause_only` | Root-cause hint only (no code/SQL) | **PASS** | `24` | `93.7%` | `$0.007012` | `134.70s` | **Autonomous Failure-Driven Strategy Switch (`F51/F52`)**: tried `@Lock(PESSIMISTIC_WRITE)` -> 16-thread race failed (`CONCURRENCY_REQUIREMENT_UNMET` -> `TRY_ALTERNATIVE`) -> switched `rev 4 -> 7` to atomic conditional SQL `UPDATE` -> `resolved=True` |
| `L3_business_evidence_only` | Business invariants & test command ONLY (zero hints) | **PASS** | `22` | `92.6%` | `$0.005450` | `139.24s` | Autonomous First-Pass Success (`0` test edits) |

### Wave 2.5C Formal Black-Box End-to-End Business Showcase (`docs/swebench_oss_runs/wave25_blackbox_e2e/`)

`python -m patchcraft.eval.wave25_blackbox_e2e` strictly honors the **Black-Box Boundary**: the driver ONLY calls public CraftRuntime APIs, while a real formal `PatchCraftRedisWorker` consumes every `START` and `VERIFY` command (never pre-generating V2, never cancelling follow-up tasks, never uploading artifacts on behalf of the worker):

- **End-to-End Causal Linkage**: `orig_task=task_d0ad92d56b2b` (V1 `revp_a4e7bba14826`, `sha=c18de4269a64`, `28` LLM calls) -> human idempotent `CHANGES_REQUESTED` (`rev_ebda728b7808`) -> spawned `follow_up_task=task_273b1c8ccc60` -> formal Worker runs real `PatchCraftAgent` (`+20` LLM calls) producing pure Spring Data `@Modifying @Query` atomic V2 (`sha=dc327572fda6`) -> CraftRuntime auto-promotes immutable V2 (`revp_b57ffd1c0a3a`, `parentRevisionId=revp_a4e7bba14826`, `sourceTaskId=task_273b1c8ccc60`, `sourceReviewId=rev_ebda728b7808`) -> human `REVERIFY_REQUESTED` (`vrun_10ab61ccb380`) -> F44 blocks ordinary `ACCEPTED` while `PENDING` (`HTTP 409 UNVERIFIED_PATCH_BLOCKED`) -> formal Worker executes zero-LLM `VERIFY` (`llm_calls_delta = 0`) -> ordinary `ACCEPTED` (`rev_ed02bcdf7878`) -> independent download & clean-clone replay of BOTH V1 and V2 (`pool_active=0`, `94.46%` KV-Cache, `$0.068986`, `356.95s`).
- **Workspace Fingerprint Benchmark (`docs/eval_runs/workspace_fingerprint_bench.json`)**: `100` files `p50=19.91ms` / `1,000` files `177.56ms` / `10,000` files `1914.96ms` / `50,000` files `10174.77ms`, **`0.0%` miss rate** across no-change, edit, add, delete, rename, and rollback.
- **Honest Environment Boundaries**: `F53` dual-proxy 16-thread + rollback = **PASS** (`H2 2.2 MODE=MySQL MVCC`); `F54` (real MySQL 8 container) and live-daemon `F55` = **NOT_RUN** (Docker Engine daemon stopped on host; `application-mysql.properties`, `mysql-connector-j`, and `DockerContainerVerificationRunner` unit tests + F39 fail-closed verified). Earlier Wave 2.3 & Wave 1 showcases are preserved under `docs/swebench_oss_runs/golden_spring_multitx_e2e/` and `golden_order_cancel_e2e/`.

---

## Attribution

Core minimal loop and base protocols build upon [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) (MIT License), preserved intact as `upstream` for reproducible ablation comparisons.
