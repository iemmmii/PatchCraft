# PatchCraft — Autonomous Software Engineering Agent Engine

**PatchCraft** is an autonomous coding & bug-fixing Agent engine built on top of [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) (`v3.1.0`, preserved untouched under `src/minisweagent/` as the pure **Baseline v0** control group).

It is designed as **Project 1 (Python Agent Execution Kernel)** of a dual-project engineering suite, cleanly decoupled via shared JSON Schema contracts (`contracts/`) from **CraftRuntime** (**Project 2**, Java 17 + Spring Boot 3 distributed orchestrator, Docker Warm Pool, Event Sourcing, HITL approval, and LLM Gateway).

---

## Core Engineering Highlights (`src/patchcraft/`)

| Layer | Module | Engineering Problem Solved |
| :--- | :--- | :--- |
| **Cross-Language Contracts** | `contracts/` & `patchcraft/contracts/` | Strict Draft 2020-12 JSON Schemas (`TaskCommand`, `AgentEvent`, `CheckpointState`) + OpenAI-compatible LLM Proxy header contract shared with **CraftRuntime**. |
| **Event Sourcing & Durable Resume** | `sinks/`, `checkpoint/`, `agents/patchcraft_agent.py` | Strictly monotonic `seq_id` event stream (`JsonlEventSink`, SSE `Last-Event-ID` compatible), atomic pure-JSON `CheckpointState` snapshots, and stateless cross-worker `resume_from_checkpoint()`. |
| **Warm Pool Sandbox Attachment** | `environments/attachable_docker.py` | Extends `DockerEnvironment` to attach to pre-allocated external containers (`attach(container_id)`) without invoking `docker run` or destroying pool-owned containers, plus cross-platform cleanup. |
| **Policy Guard & Stateless HITL** | `policy/guard.py` | Enforces `DENY` / `REQUIRE_APPROVAL` rules on risky commands and protected paths; suspends with `WAITING_APPROVAL` checkpoint to release worker threads immediately until human review. |
| **Context Engineering** | `context/externalizer.py`, `context/hierarchical.py` | Externalizes oversized tool logs (`>4000` chars / `>120` lines) with Python/Java error highlights + `sed -n` pointers; KV-Cache friendly hierarchical compaction preserving static prefix & rolling verbatim recent turns. |
| **Codebase Awareness & Guardrails** | `codebase/repo_map.py`, `guards/doom_loop.py` | Aider-inspired PageRank structural `<repo_map>` supporting both **Python (AST)** and **Java** with Issue-mention boost; `DoomLoopDetector` catching repeated commands, `A-B-A-B` oscillations, and normalized error loops. |
| **Subagent & MCP Progressive Discovery** | `subagent/explorer.py`, `mcp/tool_search.py` | Read-only isolated exploration subagents (sync & parallel) preventing context pollution; BM25 `ToolSearchRegistry` with lazy schema activation & JSON Schema validation to slash prompt schema tokens. |
| **Ablation Evaluation Harness** | `eval/runner.py` | Built-in `v0_baseline` -> `v3_full` ablation runner generating JSON metrics & Markdown delta tables (`Resolve Rate`, `Avg Steps`, `Avg Tokens`, `Cache Hit Rate`, `P95 Latency`). |

---

## Project Layout

```text
PatchCraft/
├── contracts/                      # Shared JSON Schemas & LLM Proxy spec for CraftRuntime
├── src/
│   ├── minisweagent/               # Upstream mini-swe-agent v3.1.0 (pure Baseline v0)
│   └── patchcraft/                 # PatchCraft engineering engine
│       ├── agents/                 # PatchCraftAgent (cloud hooks + ablation switches)
│       ├── checkpoint/             # Atomic CheckpointStore
│       ├── cli/                    # DeepSeek smoke runner
│       ├── codebase/               # Python/Java PageRank RepoMap & diagnostics
│       ├── config/                 # DeepSeek YAML configuration
│       ├── context/                # OutputExternalizer & HierarchicalContextManager
│       ├── contracts/              # Pydantic v2 models validated against contracts/*.schema.json
│       ├── environments/           # AttachableDockerEnvironment
│       ├── eval/                   # AblationEvalRunner & sample Python/Java tasks
│       ├── guards/                 # DoomLoopDetector
│       ├── mcp/                    # ToolSearchRegistry (progressive disclosure)
│       ├── policy/                 # CommandPolicyGuard & ApprovalRequired
│       ├── sinks/                  # EventSink & JsonlEventSink
│       └── subagent/               # Read-only ExplorationSubagentRunner
└── tests/patchcraft/               # 23 deterministic unit & end-to-end lifecycle tests
```

---

## Quick Start

### 1. Run Unit & Contract Compliance Tests (No API Key Required)

```powershell
$env:PYTHONPATH = "src"
$env:MSWEA_SILENT_STARTUP = "1"
pytest -v tests/patchcraft
```

### 2. Configure DeepSeek API & Run Live Smoke Test

```powershell
# 1. Copy template and add your DEEPSEEK_API_KEY (gitignored)
Copy-Item .env.example .env

# 2. Install runtime dependencies in .venv
.\.venv\Scripts\pip install -e .

# 3. Run a live Docker sandbox smoke task
.\.venv\Scripts\python -m patchcraft.cli.run_deepseek_smoke --task "Inspect /workspace and summarize repository layout"
```

---

## Attribution

Core minimal loop and base protocols build upon [`SWE-agent/mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent) (MIT License), preserved intact as `upstream` for reproducible ablation comparisons.
