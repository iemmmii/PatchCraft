from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

import typer

from patchcraft.codebase import RepoMapConfig, RepoMapGenerator

app = typer.Typer(help="PatchCraft — Autonomous Software Engineering Agent CLI")


@app.command()
def repomap(
    path: str = typer.Argument(".", help="Repository root directory to index"),
    query: str = typer.Option("", "--query", "-q", help="Optional issue query for PageRank mention boost"),
    max_tokens: int = typer.Option(1500, "--max-tokens", help="Maximum output token budget"),
) -> None:
    """Generate a structural PageRank <repo_map> for Python, Java, TypeScript, and Go repositories."""
    gen = RepoMapGenerator(RepoMapConfig(max_tokens=max_tokens, min_files_for_map=1))
    rendered = gen.render(path, query_text=query)
    if not rendered:
        typer.echo("No supported source files found.")
        raise typer.Exit(code=1)
    typer.echo(rendered)


@app.command()
def worker(
    redis_url: str = typer.Option(
        "redis://localhost:6379/0",
        envvar="PATCHCRAFT_REDIS_URL",
        help="Redis URL shared with CraftRuntime",
    ),
    control_plane_url: str = typer.Option(
        "http://localhost:8080",
        envvar="PATCHCRAFT_CONTROL_PLANE_URL",
        help="CraftRuntime base URL for checkpoints, execution leases, and fleet heartbeat",
    ),
    consumer_name: str = typer.Option(
        "worker-1",
        envvar="PATCHCRAFT_CONSUMER_NAME",
        help="Unique Redis consumer name / workerId",
    ),
    internal_token: str | None = typer.Option(
        None,
        envvar="PATCHCRAFT_INTERNAL_TOKEN",
        help="Optional X-Craft-Internal-Token shared secret for CraftRuntime /internal/** endpoints",
    ),
    max_concurrency: int = typer.Option(
        1,
        envvar="PATCHCRAFT_MAX_CONCURRENCY",
        help="Actual concurrent task capacity advertised in V13/V14 worker registry (1 for serial loop)",
    ),
    capabilities: str = typer.Option(
        "treesitter,lsp-diagnostics,git-worktree,python-3.13",
        envvar="PATCHCRAFT_WORKER_CAPABILITIES",
        help="Comma-separated worker capabilities advertised to CraftRuntime scheduler",
    ),
    heartbeat_interval: float = typer.Option(
        15.0,
        envvar="PATCHCRAFT_HEARTBEAT_INTERVAL_SEC",
        help="Background fleet heartbeat interval in seconds",
    ),
) -> None:
    """Start a stateless PatchCraft Redis Stream worker connected to CraftRuntime with managed fleet heartbeat."""
    import time

    import redis

    from patchcraft.worker import PatchCraftRedisWorker

    cap_list = [c.strip() for c in capabilities.split(",") if c.strip()]
    client = redis.Redis.from_url(redis_url, decode_responses=True)
    w = PatchCraftRedisWorker(
        redis_client=client,
        control_plane_url=control_plane_url,
        internal_token=internal_token,
        consumer_name=consumer_name,
        max_concurrency=max_concurrency,
        capabilities=cap_list,
    )
    while True:
        try:
            w.ensure_consumer_group()
            break
        except Exception as exc:
            typer.echo(f"Waiting for Redis at {redis_url}: {exc}", err=True)
            time.sleep(2)

    if control_plane_url:
        w.start_fleet_heartbeat_loop(interval_s=heartbeat_interval)

    typer.echo(
        f"PatchCraft worker '{consumer_name}' listening on {redis_url} "
        f"(control plane: {control_plane_url}, capabilities={cap_list})"
    )
    tick = 0
    try:
        while True:
            try:
                if tick % 30 == 0 and not w.draining:
                    w.reclaim_stale_pending(min_idle_ms=60_000, count=1)
                w.poll_once(block_ms=2000, count=1)
                tick += 1
            except Exception as exc:
                typer.echo(f"Worker loop error: {exc}", err=True)
                time.sleep(1)
    except KeyboardInterrupt:
        typer.echo("PatchCraft worker shutting down cleanly.")
    finally:
        w.stop_fleet_heartbeat_loop()


@app.command(name="grep")
def grep_code(
    pattern: str = typer.Argument(..., help="Literal substring or regex pattern to search across code & config files"),
    repo: str = typer.Option(".", "--repo", "-r", help="Repository root directory"),
    glob: str = typer.Option("", "--glob", "-g", help="Optional filename/path glob filter (e.g. '*.java')"),
    regex: bool = typer.Option(False, "--regex", "-E", help="Treat pattern as a regular expression"),
    ignore_case: bool = typer.Option(False, "--ignore-case", "-i", help="Case-insensitive matching"),
    limit: int = typer.Option(30, "--limit", "-n", help="Maximum matched lines to return"),
) -> None:
    """AST-aware workspace grep binding every matched line to its enclosing Tree-sitter symbol."""
    from patchcraft.codebase import CodebaseSearchIndex

    idx = CodebaseSearchIndex(repo)
    try:
        hits = idx.grep(pattern, regex=regex, case_sensitive=not ignore_case, glob_pattern=glob, limit=limit)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(CodebaseSearchIndex.format_grep_hits(hits, pattern))


@app.command(name="find-symbol")
def find_symbol(
    path: str = typer.Argument(".", help="Repository root directory"),
    symbol: str = typer.Argument(..., help="Symbol name or substring to locate"),
    refs: bool = typer.Option(False, "--refs", help="Also list cross-file references"),
) -> None:
    """Search multi-language Tree-sitter symbol definitions (and optional references)."""
    from patchcraft.codebase import CodebaseSearchIndex

    idx = CodebaseSearchIndex(path)
    defs = idx.find_definitions(symbol)
    typer.echo(CodebaseSearchIndex.format_definitions(defs, symbol))
    if refs:
        found_refs = idx.find_references(symbol)
        typer.echo("")
        typer.echo(CodebaseSearchIndex.format_references(found_refs, symbol))


@app.command(name="select-tests")
def select_tests(
    path: str = typer.Argument(".", help="Repository root directory"),
    changed: list[str] = typer.Option(
        [],
        "--changed",
        "-c",
        help="Changed relative file path(s) (defaults to current git status)",
    ),
) -> None:
    """Compute AST-impacted targeted test files and minimal pytest/Maven verification commands."""
    from patchcraft.codebase import AffectedTestSelector

    selector = AffectedTestSelector(path)
    res = selector.select(changed if changed else None)
    typer.echo(res.format_text())


@app.command(name="verify-patch")
def verify_patch(
    repo: str = typer.Argument(..., help="Target Git repository path"),
    patch_file: str = typer.Argument(..., help="Unified diff patch file to verify in an isolated worktree"),
    cmd: str = typer.Option("python -m pytest -q", "--cmd", "-c", help="Verification test command"),
    allow_test_edits: bool = typer.Option(False, "--allow-test-edits", help="Allow edits to test files"),
) -> None:
    """Verify a unified diff patch against a clean Git worktree with SWE-bench-style anti-tampering checks."""
    from pathlib import Path

    from patchcraft.eval import HoldoutPatchVerifier

    patch_text = Path(patch_file).read_text(encoding="utf-8")
    res = HoldoutPatchVerifier().verify(
        repo,
        patch_text,
        verify_command=cmd,
        disallow_test_edits=not allow_test_edits,
    )
    typer.echo(res.model_dump_json(indent=2))
    if not res.resolved:
        raise typer.Exit(code=1)


@app.command(name="tools-schema")
def tools_schema(
    fmt: str = typer.Option("openai", "--format", "-f", help="Output format: openai | raw"),
) -> None:
    """Export PatchCraft's strict Draft 2020-12 native function-calling tool schemas."""
    import json

    from patchcraft.tools.native_tools import NativeToolSchemaRegistry

    reg = NativeToolSchemaRegistry()
    if fmt == "raw":
        payload = [s.model_dump(mode="json") for s in reg.list_specs()]
    else:
        payload = reg.to_openai_tools()
    typer.echo(json.dumps(payload, indent=2))


@app.command(name="export-swebench")
def export_swebench(
    input_path: str = typer.Argument(..., help="Path to a PatchCraft results.json file or directory of eval runs"),
    output_path: str = typer.Option("predictions.jsonl", "--out", "-o", help="Target SWE-bench predictions (.jsonl or .json)"),
    model_name: str = typer.Option("patchcraft-v3-deepseek", "--model", "-m", help="model_name_or_path recorded in predictions"),
) -> None:
    """Convert PatchCraft benchmark results into official SWE-bench predictions.jsonl / preds.json format."""
    import json
    from pathlib import Path

    from patchcraft.eval.swebench_adapter import export_swebench_jsonl, export_swebench_predictions

    src = Path(input_path)
    result_files = sorted(src.rglob("results.json")) if src.is_dir() else [src]
    predictions: list[dict[str, str]] = []

    for rf in result_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "model_patch" in data:
            iid = str(data.get("instance_id") or data.get("task_id") or rf.parent.name)
            predictions.append({"instance_id": iid, "model_patch": str(data.get("model_patch") or "")})
        elif isinstance(data, dict) and isinstance(data.get("runs"), list):
            for run in data["runs"]:
                if isinstance(run, dict) and run.get("instance_id"):
                    predictions.append(
                        {
                            "instance_id": str(run["instance_id"]),
                            "model_patch": str(run.get("model_patch") or ""),
                        }
                    )
        elif isinstance(data, list):
            for row in data:
                if isinstance(row, dict) and row.get("instance_id"):
                    predictions.append(
                        {
                            "instance_id": str(row["instance_id"]),
                            "model_patch": str(row.get("model_patch") or ""),
                        }
                    )

    out = Path(output_path)
    if out.suffix.lower() == ".json":
        export_swebench_predictions(predictions, out, model_name_or_path=model_name)
    else:
        export_swebench_jsonl(predictions, out, model_name_or_path=model_name)
    typer.echo(f"Exported {len(predictions)} SWE-bench prediction(s) -> {out}")


@app.command(name="diff-runs")
def diff_runs(
    baseline: str = typer.Argument(..., help="Baseline eval results.json, directory, checkpoint .json, or event log .jsonl/.ndjson"),
    candidate: str = typer.Argument(..., help="Candidate eval results.json, directory, checkpoint .json, or event log .jsonl/.ndjson"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON diff report instead of Markdown table"),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 1 when candidate verdict is REGRESSED"),
) -> None:
    """Compare two PatchCraft benchmark runs or trajectories side-by-side (steps, cost, KV-Cache, churn)."""
    from patchcraft.eval.comparator import RunComparator

    report = RunComparator().compare(baseline, candidate)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.render_markdown())
    if fail_on_regression and report.verdict == "REGRESSED":
        raise typer.Exit(code=1)


@app.command(name="audit-evals")
def audit_evals(
    eval_dir: str = typer.Argument("docs/eval_runs", help="Directory containing archived PatchCraft benchmark runs"),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if any archived run fails integrity/security/secret audit"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON audit report"),
) -> None:
    """Audit all archived eval runs for report completeness, diff validity, zero test edits, security & secret leaks."""
    from patchcraft.eval.suite_audit import EvalSuiteAuditor

    report = EvalSuiteAuditor().audit(eval_dir)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.render_markdown())
    if strict and not report.passed:
        raise typer.Exit(code=1)


@app.command(name="eval-report")
def eval_report(
    eval_dir: str = typer.Argument("docs/eval_runs", help="Directory containing archived PatchCraft benchmark runs"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report instead of Markdown leaderboard"),
    min_resolve_rate: float = typer.Option(80.0, "--min-resolve-rate", help="CI gate minimum resolve rate (%)"),
    min_cache_hit: float = typer.Option(60.0, "--min-cache-hit", help="CI gate minimum avg KV-Cache hit (%)"),
    enforce_gate: bool = typer.Option(False, "--enforce-gate", help="Exit 1 when CI quality gate fails"),
) -> None:
    """Aggregate archived benchmark runs into a unified Markdown/JSON leaderboard and enforce CI quality gates."""
    from patchcraft.eval.leaderboard import EvalGateThresholds, EvalLeaderboardAggregator

    thresholds = EvalGateThresholds(
        min_resolve_rate_pct=min_resolve_rate,
        min_avg_cache_hit_pct=min_cache_hit,
    )
    report = EvalLeaderboardAggregator(thresholds).aggregate(eval_dir)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.render_markdown())
    if enforce_gate and not report.gate_passed:
        raise typer.Exit(code=1)


@app.command(name="dep-graph")
def dep_graph(
    repo: str = typer.Argument(".", help="Repository root directory to analyze"),
    fmt: str = typer.Option("markdown", "--format", "-f", help="Output format: markdown | mermaid | json"),
    top: int = typer.Option(15, "--top", "-n", help="Maximum hotspots/nodes to display"),
    include_tests: bool = typer.Option(False, "--include-tests", help="Include test files in dependency graph"),
) -> None:
    """Build a Tree-sitter AST dependency graph, detect circular cycles (Tarjan SCC), and rank hotspots."""
    from patchcraft.codebase.dep_graph import AstDependencyGraphAnalyzer

    report = AstDependencyGraphAnalyzer(repo).analyze(include_tests=include_tests)
    if fmt == "json":
        typer.echo(report.model_dump_json(indent=2))
    elif fmt == "mermaid":
        typer.echo(report.render_mermaid(max_nodes=top))
    else:
        typer.echo(report.render_markdown(top_n=top))


@app.command(name="rename-symbol")
def rename_symbol(
    old_name: str = typer.Argument(..., help="Exact identifier name to rename"),
    new_name: str = typer.Argument(..., help="Replacement valid identifier name"),
    repo: str = typer.Option(".", "--repo", "-r", help="Repository root directory"),
    glob: str = typer.Option("", "--glob", "-g", help="Optional filename/path glob filter (e.g. '*.py')"),
    apply: bool = typer.Option(False, "--apply", help="Apply changes to disk (defaults to safe dry-run preview)"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON result"),
) -> None:
    """AST-precision multi-file symbol refactoring (preserves comments, string literals & substrings)."""
    from patchcraft.tools.renamer import AstSymbolRenamer

    try:
        res = AstSymbolRenamer(repo).rename(old_name, new_name, scope_glob=glob, dry_run=not apply)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if as_json:
        typer.echo(res.model_dump_json(indent=2))
    else:
        typer.echo(res.format_text())
    if not res.ok:
        raise typer.Exit(code=1)


@app.command(name="outline")
def outline_file(
    rel_path: str = typer.Argument(..., help="Relative source file path inside the repository"),
    repo: str = typer.Option(".", "--repo", "-r", help="Repository root directory"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON outline summary"),
) -> None:
    """Print the compact Tree-sitter AST skeleton of a source file (saving 85%-95% lines vs full read)."""
    from patchcraft.codebase.symbol_reader import SymbolContextReader

    try:
        summary = SymbolContextReader(repo).outline_file(rel_path)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if as_json:
        typer.echo(summary.model_dump_json(indent=2))
    else:
        typer.echo(summary.format_text())


@app.command(name="review-patch")
def review_patch(
    patch_file: str = typer.Argument(..., help="Path to a unified git diff patch file"),
    repo: str | None = typer.Option(None, "--repo", "-r", help="Optional repository root for Tree-sitter AST symbol attribution"),
    allow_test_edits: bool = typer.Option(False, "--allow-test-edits", help="Allow test file modifications without warning"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON review report"),
) -> None:
    """Run AST-aware pre-submission semantic & security self-review on a unified diff."""
    from pathlib import Path

    from patchcraft.guards.patch_reviewer import SemanticPatchReviewer

    report = SemanticPatchReviewer().review_diff(
        Path(patch_file).read_text(encoding="utf-8"),
        repo_root=repo,
        disallow_test_edits=not allow_test_edits,
    )
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.format_text())
    if report.verdict == "BLOCK":
        raise typer.Exit(code=1)


@app.command(name="read-symbol")
def read_symbol(
    query: str = typer.Argument(..., help="Symbol name, Class.method, or rel/path.java::symbol to slice via Tree-sitter AST"),
    repo: str = typer.Option(".", "--repo", "-r", help="Repository root directory"),
    max_matches: int = typer.Option(3, "--max-matches", "-n", help="Maximum symbol definitions to print"),
) -> None:
    """Slice ONLY the exact AST span of a Python/Java/TypeScript/Go symbol to avoid reading giant files."""
    from patchcraft.codebase.symbol_reader import SymbolContextReader

    slices = SymbolContextReader(repo).read_symbol(query, max_matches=max_matches)
    typer.echo(SymbolContextReader.format_slices(slices, query))
    if not slices:
        raise typer.Exit(code=1)


@app.command(name="parse-errors")
def parse_errors(
    log_file: str = typer.Argument(..., help="Path to a compiler/test failure log file (pytest, javac/mvn, tsc, go test)"),
    repo: str | None = typer.Option(None, "--repo", "-r", help="Optional workspace root for path resolution & Tree-sitter AST binding"),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON report instead of compact text"),
) -> None:
    """Parse noisy multi-language compiler/test stack traces into workspace-filtered AST failure locations."""
    from pathlib import Path

    from patchcraft.codebase.failure_parser import FailureDiagnosticsParser

    raw = Path(log_file).read_text(encoding="utf-8", errors="replace")
    report = FailureDiagnosticsParser(repo).parse(raw)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.format_compact() or "No structured failure frames detected.")


@app.command(name="scan-patch")
def scan_patch(
    patch_file: str = typer.Argument(..., help="Path to a unified git diff patch file to scan for secrets & injection sinks"),
    fail_on_high: bool = typer.Option(True, "--fail-on-high/--no-fail-on-high", help="Exit 1 when CRITICAL/HIGH findings exist"),
) -> None:
    """Scan added lines of a unified diff for hardcoded secrets, unsafe sinks, and debug leftovers."""
    from pathlib import Path

    from patchcraft.guards.patch_security import PatchSecurityScanner

    report = PatchSecurityScanner().scan_diff(Path(patch_file).read_text(encoding="utf-8"))
    typer.echo(report.format_text())
    if fail_on_high and (report.critical_count > 0 or report.high_count > 0):
        raise typer.Exit(code=1)


@app.command(name="pr-summary")
def pr_summary(
    patch_file: str = typer.Argument(..., help="Path to a unified git diff patch file"),
    repo: str | None = typer.Option(None, "--repo", "-r", help="Optional repository root for Tree-sitter AST symbol attribution"),
    trace: str | None = typer.Option(None, "--trace", "-t", help="Optional JsonlEventSink or CheckpointState file for telemetry"),
    title: str = typer.Option("PatchCraft Automated Fix", "--title", help="Markdown heading for the PR summary"),
) -> None:
    """Generate a ready-to-post GitHub PR Markdown report with AST-attributed symbols and cost/cache telemetry."""
    from pathlib import Path

    from patchcraft.eval import PrReportGenerator, TrajectoryAnalyzer

    patch_text = Path(patch_file).read_text(encoding="utf-8")
    traj = TrajectoryAnalyzer().analyze_file(trace) if trace else None
    report = PrReportGenerator().generate(patch_text, title=title, repo_root=repo, trajectory=traj)
    typer.echo(report.render_markdown())


@app.command(name="replay")
def replay_trajectory(
    checkpoint_file: str = typer.Argument(..., help="Path to a recorded PatchCraft CheckpointState (.json) file"),
    repo: str = typer.Option(".", "--repo", "-r", help="Target Git repository to replay against in an isolated worktree"),
    assert_patch: str | None = typer.Option(None, "--assert-patch", help="Optional golden unified diff file to verify SHA-256 parity"),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON replay report"),
) -> None:
    """Deterministically replay a recorded agent trajectory against an isolated Git worktree with $0 API cost."""
    from pathlib import Path

    from patchcraft.eval.replay_harness import TrajectoryReplayVerifier

    expected = Path(assert_patch).read_text(encoding="utf-8") if assert_patch else None
    report = TrajectoryReplayVerifier().replay_checkpoint(checkpoint_file, repo, expected_patch=expected)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.format_text())
    if not report.passed:
        raise typer.Exit(code=1)


@app.command(name="inspect")
def inspect_trajectory(
    artifact: str = typer.Argument(..., help="Path to a PatchCraft JsonlEventSink (.jsonl) or CheckpointState (.json) file"),
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON report instead of Markdown"),
) -> None:
    """Profile a PatchCraft run: KV-Cache hit/break detection, token breakdown, HITL waits, and guard metrics."""
    from patchcraft.eval import TrajectoryAnalyzer

    report = TrajectoryAnalyzer().analyze_file(artifact)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(report.render_markdown())


@app.command(name="stats")
def run_stats(
    artifact: str = typer.Argument(..., help="Path to a PatchCraft CheckpointState (.json) or JsonlEventSink (.jsonl) file"),
    context_window: int = typer.Option(128_000, "--context-window", help="Model context window size for fill-ratio stats"),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON summary"),
) -> None:
    """Summarize step, token, KV-Cache hit %, estimated USD cache savings, and context pressure for a run."""
    import json
    from pathlib import Path

    from patchcraft.context.budget_monitor import ContextBudgetConfig, ContextBudgetMonitor
    from patchcraft.eval import TrajectoryAnalyzer

    src = Path(artifact)
    if not src.is_file():
        typer.echo(f"Artifact not found: {artifact}", err=True)
        raise typer.Exit(code=2)

    traj = TrajectoryAnalyzer().analyze_file(src)
    last_prompt = 0
    if src.suffix.lower() == ".json":
        try:
            raw = json.loads(src.read_text(encoding="utf-8"))
            bm_state = (raw.get("context_state") or {}).get("budget_monitor") or {}
            last_prompt = int(bm_state.get("last_prompt_tokens") or 0)
        except Exception:
            last_prompt = 0

    mon = ContextBudgetMonitor(ContextBudgetConfig(context_window_tokens=context_window))
    mon.last_prompt_tokens = last_prompt
    snap = mon.snapshot(
        step=traj.total_steps,
        step_limit=0,
        cost_usd=traj.cost_usd,
        cost_limit=0.0,
        total_prompt_tokens=traj.prompt_tokens,
        total_cached_tokens=traj.cached_tokens,
        total_completion_tokens=traj.completion_tokens,
    )
    # DeepSeek cache discount: $0.28/1M uncached vs $0.028/1M cached -> $0.252/1M saved
    est_cache_savings_usd = round((traj.cached_tokens / 1_000_000.0) * (0.28 - 0.028), 6)
    summary = {
        "task_id": traj.task_id,
        "status": traj.status,
        "steps": traj.total_steps,
        "cost_usd": round(traj.cost_usd, 6),
        "estimated_cache_savings_usd": est_cache_savings_usd,
        "prompt_tokens": traj.prompt_tokens,
        "cached_tokens": traj.cached_tokens,
        "completion_tokens": traj.completion_tokens,
        "kv_cache_hit_pct": snap.kv_cache_hit_pct,
        "kv_cache_breaks": len(traj.cache_breaks),
        "doom_loop_triggers": traj.doom_loop_triggers,
        "last_prompt_tokens": snap.last_prompt_tokens,
        "window_fill_pct": snap.window_fill_pct,
        "pressure_level": snap.pressure_level,
    }
    if as_json:
        typer.echo(json.dumps(summary, indent=2))
    else:
        typer.echo(mon.format_status_report(snap))
        typer.echo(
            f"  Task / Status  : {traj.task_id} ({traj.status})\n"
            f"  Cache Savings  : ${est_cache_savings_usd:.6f} | Cache Breaks: {len(traj.cache_breaks)} | Doom Loops: {traj.doom_loop_triggers}"
        )


@app.command(name="check-regression")
def check_regression_cmd(
    baseline: str = typer.Argument(..., help="Baseline results.json, CheckpointState, or NDJSON event log"),
    candidate: str = typer.Argument(..., help="Candidate results.json, CheckpointState, or NDJSON event log"),
    max_step_delta: int = typer.Option(2, "--max-step-delta", help="Max allowed step increase"),
    max_cost_pct: float = typer.Option(25.0, "--max-cost-pct", help="Max allowed percentage USD cost increase"),
    max_cache_drop: float = typer.Option(5.0, "--max-cache-drop", help="Max allowed KV-Cache hit drop in percentage points"),
    max_churn_delta: int | None = typer.Option(None, "--max-churn-delta", help="Optional max allowed diff churn increase"),
    allow_cache_breaks: bool = typer.Option(False, "--allow-cache-breaks", help="Do not fail on candidate KV-Cache breaks"),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON report"),
) -> None:
    """Enforce hard step, cost, KV-Cache, and security regression budgets between two runs."""
    from patchcraft.eval import RegressionGatePolicy, TrajectoryRegressionGate

    pol = RegressionGatePolicy(
        max_step_delta=max_step_delta,
        max_cost_delta_pct=max_cost_pct,
        max_kv_cache_drop_pp=max_cache_drop,
        max_churn_delta=max_churn_delta,
        require_zero_cache_breaks=not allow_cache_breaks,
    )
    rep = TrajectoryRegressionGate(pol).evaluate(baseline, candidate)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown())
    if not rep.passed:
        raise typer.Exit(code=1)


@app.command(name="call-graph")
def call_graph_cmd(
    repo: str = typer.Argument(".", help="Repository root directory"),
    symbol: str = typer.Argument(..., help="Target function or method name (short or Class.method)"),
    direction: str = typer.Option("both", "--direction", "-d", help="Trace direction: both | callers | callees"),
    depth: int = typer.Option(2, "--depth", help="Maximum BFS hop depth (1-5)"),
    include_tests: bool = typer.Option(False, "--include-tests", help="Include test files in call graph"),
    mermaid: bool = typer.Option(False, "--mermaid", help="Output Mermaid flowchart LR diagram"),
    as_json: bool = typer.Option(False, "--json", help="Output structured JSON report"),
) -> None:
    """Trace multi-hop Tree-sitter AST callers and callees for a function or method."""
    from patchcraft.codebase.call_graph import AstCallGraphAnalyzer

    rep = AstCallGraphAnalyzer(repo, include_tests=include_tests).analyze(
        symbol,
        direction=direction,
        max_depth=depth,
    )
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    elif mermaid:
        typer.echo(rep.render_mermaid())
    else:
        typer.echo(rep.format_text())


@app.command(name="churn-risk")
def churn_risk_cmd(
    repo: str = typer.Argument(".", help="Git repository root directory"),
    days: int = typer.Option(90, "--days", "-d", help="Lookback window in days"),
    top: int = typer.Option(15, "--top", "-n", help="Maximum hotspots to display"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Rank churn-heavy and bug-fix-dense files using Git history + Tree-sitter AST complexity."""
    from patchcraft.codebase.churn_risk import GitChurnRiskAnalyzer

    rep = GitChurnRiskAnalyzer(repo).analyze(days=days, top_n=top)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown(top_n=top))


@app.command(name="check-conflicts")
def check_conflicts_cmd(
    patch_a: str = typer.Argument(..., help="Path to first unified diff patch file"),
    patch_b: str = typer.Argument(..., help="Path to second unified diff patch file"),
    repo: str | None = typer.Option(None, "--repo", "-r", help="Optional git repo to verify 3-way git apply composability"),
    proximity: int = typer.Option(0, "--proximity", help="Warn when hunks in the same file are within N lines"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Detect overlapping hunks and 3-way apply conflicts between two candidate patches."""
    from pathlib import Path

    from patchcraft.tools.patch_conflict import PatchConflictAnalyzer

    rep = PatchConflictAnalyzer().analyze(
        Path(patch_a).read_text(encoding="utf-8"),
        Path(patch_b).read_text(encoding="utf-8"),
        repo_root=repo,
        proximity_lines=proximity,
    )
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown())
    if rep.has_conflicts:
        raise typer.Exit(code=1)


@app.command(name="check-breaking")
def check_breaking_cmd(
    repo: str = typer.Argument(".", help="Git repository root directory"),
    base_ref: str = typer.Option("HEAD", "--base-ref", help="Git ref to compare working tree against"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Detect removed public symbols or incompatible signature breaks in working-tree edits."""
    from patchcraft.guards.breaking_changes import ApiBreakingChangeDetector

    rep = ApiBreakingChangeDetector().check_working_tree(repo, base_ref=base_ref)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown())
    if not rep.clean:
        raise typer.Exit(code=1)


@app.command(name="memory-manage")
def memory_manage_cmd(
    store_path: str = typer.Argument(..., help="Path to EpisodicMemoryStore JSONL file"),
    action: str = typer.Option("stats", "--action", "-a", help="stats | search | prune | export | import"),
    query: str = typer.Option("", "--query", "-q", help="Search query (when action=search)"),
    out_file: str = typer.Option("", "--file", "-f", help="Target file path for export/import"),
    max_lessons: int = typer.Option(200, "--max", help="Max lessons retained during prune"),
    drop_failed: bool = typer.Option(False, "--drop-failed", help="Drop failed attempts during prune"),
) -> None:
    """Inspect, search, deduplicate/prune, export, or import PatchCraft episodic memory stores."""
    import json

    from patchcraft.memory import EpisodicMemoryStore

    store = EpisodicMemoryStore(store_path)
    act = action.strip().lower()
    if act == "stats":
        typer.echo(json.dumps(store.stats(), indent=2))
    elif act == "search":
        hits = store.retrieve(query, top_k=5)
        typer.echo(json.dumps([h.model_dump(mode="json") for h in hits], indent=2))
    elif act == "prune":
        typer.echo(json.dumps(store.prune(max_lessons=max_lessons, drop_failed=drop_failed), indent=2))
    elif act == "export":
        cnt = store.export_bundle(out_file)
        typer.echo(json.dumps({"exported": cnt, "file": out_file}, indent=2))
    elif act == "import":
        typer.echo(json.dumps(store.import_bundle(out_file), indent=2))
    else:
        typer.echo(f"Unknown action: {action}", err=True)
        raise typer.Exit(code=2)


@app.command(name="profile-run")
def profile_run_cmd(
    artifact: str = typer.Argument(..., help="Path to CheckpointState (.json), PatchCraft .jsonl, or CraftRuntime .ndjson"),
    top_k: int = typer.Option(5, "--top", "-n", help="Number of most expensive turns to highlight"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Profile per-turn token bottlenecks, KV-Cache efficiency grade (A-F), and optimization hints."""
    from patchcraft.eval import TrajectoryBottleneckAnalyzer

    rep = TrajectoryBottleneckAnalyzer().analyze_file(artifact, top_k=top_k)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown())


@app.command(name="eval-dashboard")
def eval_dashboard_cmd(
    eval_dir: str = typer.Argument("docs/eval_runs", help="Directory containing archived eval runs"),
    out: str = typer.Option("", "--out", "-o", help="Output HTML file path (prints HTML to stdout if omitted)"),
) -> None:
    """Generate a self-contained static HTML benchmark & security audit dashboard."""
    from patchcraft.eval import EvalDashboardGenerator

    gen = EvalDashboardGenerator()
    if out:
        written = gen.write_dashboard(eval_dir, out)
        typer.echo(f"Wrote PatchCraft eval dashboard to {written}")
    else:
        typer.echo(gen.render_html(eval_dir))


@app.command(name="check-complexity")
def check_complexity_cmd(
    repo: str = typer.Argument(".", help="Repository root directory"),
    max_cc: int = typer.Option(15, "--max-cc", help="Maximum allowed McCabe cyclomatic complexity"),
    diff_only: bool = typer.Option(False, "--diff-only", help="Scan only git-modified files vs HEAD"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Compute Tree-sitter AST McCabe cyclomatic complexity and max nesting depth."""
    from patchcraft.codebase.complexity import CodeComplexityAnalyzer

    rep = CodeComplexityAnalyzer(repo).analyze_repo(max_cc=max_cc, diff_only=diff_only)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown())
    if not rep.passed:
        raise typer.Exit(code=1)


@app.command(name="check-hygiene")
def check_hygiene_cmd(
    repo: str = typer.Argument(".", help="Git repository root directory"),
    strict: bool = typer.Option(False, "--strict", help="Treat warnings (debug prints / trailing whitespace) as failures"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Audit added (+) diff lines for leftover debug statements, merge markers, and formatting hygiene."""
    from patchcraft.guards.patch_hygiene import PatchHygieneChecker

    rep = PatchHygieneChecker().check_working_tree(repo, strict_warnings=strict)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.render_markdown())
    if not rep.clean:
        raise typer.Exit(code=1)


@app.command(name="lint")
def lint_cmd(
    file_path: str = typer.Argument(..., help="Target source file to diagnose"),
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace root directory"),
    lsp_cmd: str = typer.Option("", "--lsp-cmd", help="Optional stdio LSP server command (e.g. 'pyright-langserver --stdio')"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report"),
) -> None:
    """Run syntax, AST semantic lint, javac -Xlint, Ruff, or real LSP JSON-RPC 2.0 diagnostics on a file."""
    import shlex

    from patchcraft.codebase.lsp_diagnostics import StaticDiagnosticsEngine

    cmd_list = shlex.split(lsp_cmd) if lsp_cmd.strip() else None
    rep = StaticDiagnosticsEngine(workspace, lsp_command=cmd_list).diagnose_file(file_path)
    if as_json:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        typer.echo(rep.format_text())
    if not rep.clean:
        raise typer.Exit(code=1)


@app.command(name="mcp-server")
def mcp_server(
    repo: str = typer.Option(".", "--repo", "-r", help="Repository root directory to expose via MCP JSON-RPC 2.0"),
) -> None:
    """Start PatchCraft's built-in JSON-RPC 2.0 MCP Server over stdio."""
    from patchcraft.mcp.stdio_server import PatchCraftMcpServer

    PatchCraftMcpServer(repo).serve_stdio()


@app.command()
def doctor() -> None:
    """Run local environment health checks (Python, Tree-sitter grammars, Git, Bash, JDK, .env presence)."""
    import platform
    import shutil
    import sys
    from pathlib import Path

    from patchcraft.codebase.treesitter_extractor import is_treesitter_available
    from patchcraft.environments.local_workspace import _resolve_bash_executable

    ts = {lang: is_treesitter_available(lang) for lang in ("python", "java", "typescript")}
    git_bin = shutil.which("git")
    bash_bin = _resolve_bash_executable()
    javac_bin = shutil.which("javac")
    if not javac_bin:
        for cand in (
            Path(os.environ.get("JAVA_HOME", "")) / "bin" / "javac.exe",
            Path(r"D:\Java\jdk-17\bin\javac.exe"),
        ):
            if cand.is_file():
                javac_bin = str(cand)
                break
    jdk_dir = str(Path(javac_bin).parent) if javac_bin else None
    env_present = (Path.cwd() / ".env").is_file() or bool(os.getenv("DEEPSEEK_API_KEY"))

    typer.echo(f"PatchCraft Doctor ({platform.system()} {platform.release()})")
    typer.echo(f"  Python      : {sys.version.split()[0]} ({sys.executable})")
    typer.echo(f"  Tree-sitter : {ts}")
    typer.echo(f"  Git         : {'OK (' + git_bin + ')' if git_bin else 'MISSING'}")
    typer.echo(f"  Bash        : {'OK (' + bash_bin + ')' if bash_bin else 'FALLBACK (shell)'}")
    typer.echo(f"  JDK (javac) : {'OK (' + str(jdk_dir) + ')' if jdk_dir else 'NOT FOUND'}")
    typer.echo(f"  API Config  : {'CONFIGURED' if env_present else 'NOT CONFIGURED (optional for offline tests)'}")


@app.command("discover-tests")
def discover_tests(
    repo: Path = typer.Argument(Path("."), help="Repository root directory to inspect"),
) -> None:
    """Auto-detect project test frameworks and exact test commands (Python/Java/TS/Go)."""
    from patchcraft.codebase.test_discovery import ProjectTestDiscoverer

    rep = ProjectTestDiscoverer(repo).discover()
    typer.echo(rep.format_text())


@app.command("eval-swebench")
def eval_swebench(
    dataset: Path = typer.Argument(..., help="Path to SWE-bench / SWE-bench Lite JSONL dataset"),
    output_dir: Path = typer.Option(Path("docs/eval_runs/swebench_lite"), "--out", "-o", help="Output directory"),
    repo_cache: Path | None = typer.Option(None, "--repo-cache", help="Directory containing cloned git repo mirrors"),
    profiles: str = typer.Option("v0_baseline,v3_full", "--profiles", help="Comma-separated profiles to run"),
    model_name: str = typer.Option("deepseek/deepseek-chat", "--model", help="LiteLLM model identifier"),
    limit: int | None = typer.Option(None, "--limit", help="Optional max number of instances to run"),
    step_limit: int = typer.Option(18, "--step-limit", help="Max steps per instance"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate dataset & repo resolution without calling LLM"),
) -> None:
    """Run SWE-bench / SWE-bench Lite ablation (v0_baseline vs v3_full) and export official predictions.jsonl."""
    from patchcraft.eval.swebench_adapter import SweBenchLiteRunner, load_swebench_instances

    instances = load_swebench_instances(dataset, limit=limit)
    runner = SweBenchLiteRunner(repo_cache_dir=repo_cache, step_limit=step_limit)
    if dry_run:
        typer.echo(f"Validated {len(instances)} SWE-bench instance(s) from {dataset}:")
        for inst in instances:
            try:
                resolved = str(runner.resolve_repo_dir(inst))
            except FileNotFoundError as exc:
                resolved = f"MISSING ({exc})"
            typer.echo(f"  - {inst.instance_id} | repo={inst.repo}@{inst.base_commit[:10]} | {resolved}")
        return

    import dotenv
    import litellm
    from minisweagent.models.litellm_model import LitellmModel

    dotenv.load_dotenv(override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        typer.echo("DEEPSEEK_API_KEY environment variable is required unless --dry-run is set.", err=True)
        raise typer.Exit(code=2)
    litellm.suppress_debug_info = True

    prof_list = [p.strip() for p in profiles.split(",") if p.strip()]

    def _factory(_profile: str, _inst: object) -> LitellmModel:
        return LitellmModel(
            model_name=model_name,
            context_window=64_000,
            cost_tracking="ignore_errors",
            model_kwargs={"api_key": api_key, "temperature": 0.0},
        )

    summary = runner.run_dataset(
        instances,
        profiles=prof_list,
        model_factory=_factory,
        model_name=model_name,
        dataset_name=dataset.stem,
        output_dir=output_dir,
    )
    typer.echo(summary.to_markdown())


@app.command()
def version() -> None:
    """Print PatchCraft version and tree-sitter backend status."""
    from patchcraft.codebase.treesitter_extractor import is_treesitter_available

    langs = {lang: is_treesitter_available(lang) for lang in ("python", "java", "typescript")}
    typer.echo(f"PatchCraft 0.1.0 | tree-sitter backends: {langs}")


if __name__ == "__main__":
    app()
