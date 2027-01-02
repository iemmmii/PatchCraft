from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import Field

from minisweagent import Environment, Model
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.exceptions import FormatError, InterruptAgentFlow, Submitted

from patchcraft.agents.model_router import CostAwareModelRouter, ModelRouterConfig
from patchcraft.agents.plan_manager import PatchPlanManager
from patchcraft.checkpoint.store import CheckpointStore
from patchcraft.codebase.repo_map import RepoMapConfig, RepoMapGenerator
from patchcraft.codebase.search import CodebaseSearchIndex
from patchcraft.codebase.test_selector import AffectedTestSelector
from patchcraft.context.budget_monitor import BudgetSnapshot, ContextBudgetConfig, ContextBudgetMonitor
from patchcraft.context.externalizer import (
    ExternalizerConfig,
    OutputExternalizer,
    build_local_workspace_file_writer,
    build_sandbox_file_writer,
)
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.contracts.checkpoint import (
    CheckpointState,
    ExternalizedOutputRef,
    PendingApproval,
    RunMetrics,
    TaskStatus,
    TodoItem,
    TodoStatus,
)
from patchcraft.contracts.command import ApprovalDecision, PolicyConfig
from patchcraft.contracts.events import AgentEvent, EventType
from patchcraft.guards.doom_loop import DoomLoopConfig, DoomLoopDetector
from patchcraft.guards.feedback_advisor import FeedbackReplanAdvisor
from patchcraft.guards.submission import SubmissionGuard, SubmissionGuardConfig
from patchcraft.mcp.tool_search import ToolSearchRegistry, parse_mcp_call_command, parse_tool_search_command
from patchcraft.memory.episodic import EpisodicMemoryStore, RepairLesson
from patchcraft.policy.guard import ApprovalRequired, CommandPolicyGuard, PolicyVerdict
from patchcraft.sinks.base import EventSink, NullEventSink
from patchcraft.subagent.explorer import (
    ExplorationSubagentConfig,
    ExplorationSubagentRunner,
    parse_explore_command,
)
from patchcraft.tools.editor import StructuredFileEditor
from patchcraft.tools.native_tools import NativeToolSchemaRegistry
from patchcraft.tools.snapshot import WorkspaceSnapshotManager


class SubmissionGuardFailed(Exception):
    """Raised when mandatory SubmissionGuard validation fails after exhausting retries or errors."""

    def __init__(self, issues: list[str], reason: str = "submission_guard_failed") -> None:
        self.issues = list(issues)
        self.reason = reason
        super().__init__(f"{reason}: {'; '.join(self.issues)}")


class PatchCraftAgentConfig(AgentConfig):
    """AgentConfig extended with Stage 0 cloud hooks and Stage 1 ablation feature flags."""

    task_id: str = ""
    trace_id: str | None = None
    checkpoint_every_step: bool = True
    policy: PolicyConfig = Field(default_factory=PolicyConfig)

    # Stage 1 M2: Context Engineering ablation switches
    enable_output_externalization: bool = True
    externalizer: ExternalizerConfig = Field(default_factory=ExternalizerConfig)
    enable_budget_advisory: bool = True
    budget_monitor: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)

    # Stage 1 M3: Reliability & Codebase awareness ablation switches
    enable_doom_loop_detection: bool = True
    doom_loop: DoomLoopConfig = Field(default_factory=DoomLoopConfig)
    submission_guard: SubmissionGuardConfig = Field(default_factory=SubmissionGuardConfig)
    max_submission_retries: int = 2
    enable_repo_map: bool = False
    repo_root_for_map: str | None = None
    repo_map: RepoMapConfig = Field(default_factory=RepoMapConfig)

    # Stage 1 M4: Subagent, MCP dynamic tool discovery & structured file editor switches
    enable_subagent: bool = True
    subagent: ExplorationSubagentConfig = Field(default_factory=ExplorationSubagentConfig)
    enable_mcp_tool_search: bool = True
    workspace_root_for_editor: str | None = None
    enable_edit_semantic_lint: bool = True
    enable_episodic_memory: bool = False
    memory_top_k: int = 3
    memory_repo_name: str = ""
    model_router: ModelRouterConfig = Field(default_factory=ModelRouterConfig)


class PatchCraftAgent(DefaultAgent):
    """Cloud-ready Coding Agent built on mini-swe-agent's DefaultAgent.

    Stage 0 foundations:
    1. Structured monotonic EventSink emission (Event Sourcing & SSE compatible)
    2. Pure-JSON CheckpointState persistence & stateless resume_from_checkpoint()
    3. Command policy evaluation with stateless HITL ApprovalRequired suspension

    Stage 1 engineering upgrades (feature-flagged for ablation studies):
    4. OutputExternalizer: externalizes huge tool outputs & highlights error signals
    5. HierarchicalContextManager: KV-Cache friendly rolling-tail compaction
    6. DoomLoopDetector: detects repeated commands, A-B-A-B oscillations, & repeated errors
    7. RepoMapGenerator: PageRank structural outline for Python & Java repos
    """

    def __init__(
        self,
        model: Model,
        env: Environment,
        *,
        event_sink: EventSink | None = None,
        checkpoint_store: CheckpointStore | None = None,
        policy_guard: CommandPolicyGuard | None = None,
        sandbox_writer: Callable[[str, str], None] | None = None,
        subagent_model: Model | None = None,
        fast_model: Model | None = None,
        tool_registry: ToolSearchRegistry | None = None,
        memory_store: EpisodicMemoryStore | None = None,
        cancellation_checker: Callable[[], bool] | None = None,
        pre_finalize_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        execution_epoch: int | None = None,
        worker_id: str | None = None,
        initial_seq_id: int = 0,
        base_commit: str | None = None,
        expected_regression_command: str | None = None,
        config_class: type = PatchCraftAgentConfig,
        **kwargs: Any,
    ) -> None:
        raw_router_cfg = kwargs.get("model_router")
        if isinstance(raw_router_cfg, ModelRouterConfig):
            router_cfg = raw_router_cfg
        elif isinstance(raw_router_cfg, dict):
            router_cfg = ModelRouterConfig(**raw_router_cfg)
        else:
            router_cfg = ModelRouterConfig()
        self.model_router: CostAwareModelRouter | None = (
            CostAwareModelRouter(model, fast_model, config=router_cfg) if fast_model is not None else None
        )
        effective_model: Model = self.model_router if self.model_router is not None else model
        super().__init__(model=effective_model, env=env, config_class=config_class, **kwargs)
        self.config: PatchCraftAgentConfig
        if fast_model is not None and hasattr(self.context, "compressor_model") and getattr(self.context, "compressor_model", None) is None:
            self.context.compressor_model = fast_model
        self.task_id: str = self.config.task_id or f"task_{uuid.uuid4().hex[:12]}"
        self.event_sink: EventSink = event_sink or NullEventSink()
        self.checkpoint_store: CheckpointStore | None = checkpoint_store
        self.policy_guard: CommandPolicyGuard = policy_guard or CommandPolicyGuard(self.config.policy)
        self.output_externalizer = OutputExternalizer(self.config.externalizer)
        self.budget_monitor = ContextBudgetMonitor(self.config.budget_monitor)
        self.plan_manager = PatchPlanManager()
        self.doom_loop_detector = DoomLoopDetector(self.config.doom_loop)
        self.feedback_advisor = FeedbackReplanAdvisor(
            base_commit=base_commit,
            expected_regression_command=expected_regression_command,
        )
        self.repo_map_generator = RepoMapGenerator(self.config.repo_map)
        self.tool_registry: ToolSearchRegistry | None = tool_registry
        self.memory_store: EpisodicMemoryStore | None = memory_store
        self.cancellation_checker: Callable[[], bool] | None = cancellation_checker
        self.pre_finalize_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = pre_finalize_hook
        self.execution_epoch: int | None = execution_epoch
        self.worker_id: str | None = worker_id
        self.base_commit: str | None = base_commit
        self._initial_seq_id: int = max(0, int(initial_seq_id))
        self._current_task_text: str = ""
        self._executed_commands: list[str] = []
        self._consecutive_bash_commands: list[str] = []
        editor_root = self.config.workspace_root_for_editor or self.config.repo_root_for_map
        self.workspace_root: Path | None = (
            Path(editor_root).resolve()
            if editor_root
            else (Path(env.config.cwd).resolve() if isinstance(env, LocalWorkspaceEnvironment) else None)
        )
        self.feedback_advisor.tracker.base_commit = self.base_commit
        if self.workspace_root is not None:
            self.feedback_advisor.sync_workspace(self.workspace_root, note="initial")
        self.file_editor: StructuredFileEditor | None = (
            StructuredFileEditor(
                editor_root,
                enable_semantic_lint=self.config.enable_edit_semantic_lint,
            )
            if editor_root
            else None
        )
        self.snapshot_manager: WorkspaceSnapshotManager | None = (
            WorkspaceSnapshotManager(self.workspace_root) if self.workspace_root else None
        )
        self.native_tools = NativeToolSchemaRegistry()
        self._batch_snapshot_seq: int = 0
        self.codebase_search: CodebaseSearchIndex | None = (
            CodebaseSearchIndex(editor_root) if editor_root else None
        )
        self.test_selector: AffectedTestSelector | None = (
            AffectedTestSelector(editor_root) if editor_root else None
        )
        guard_root = editor_root or (str(self.workspace_root) if self.workspace_root else None)
        self._submission_guard_config_error: str | None = None
        if self.config.submission_guard.enabled:
            if not guard_root or not Path(guard_root).is_dir():
                self.submission_guard = None
                self._submission_guard_config_error = (
                    f"SubmissionGuard is enabled but workspace path is missing or inaccessible: {guard_root!r}"
                )
            else:
                self.submission_guard = SubmissionGuard(guard_root, self.config.submission_guard)
        else:
            self.submission_guard = None
        self._submission_rejections: int = 0
        self.subagent_runner = ExplorationSubagentRunner(
            model=subagent_model or fast_model or model,
            env=env,
            config=self.config.subagent,
        )

        if sandbox_writer is not None:
            self._sandbox_writer: Callable[[str, str], None] | None = sandbox_writer
        elif isinstance(env, DockerEnvironment):
            self._sandbox_writer = build_sandbox_file_writer(env)
        elif isinstance(env, LocalWorkspaceEnvironment):
            if self.output_externalizer.config.storage_dir_in_sandbox == "/tmp/patchcraft_outputs":
                self.output_externalizer.config.storage_dir_in_sandbox = ".patchcraft_outputs"
            self._sandbox_writer = build_local_workspace_file_writer(env.config.cwd)
        else:
            self._sandbox_writer = None

        self._seq_id: int = self._initial_seq_id
        self.latest_checkpoint_id: str | None = None
        self.todo_items: list[TodoItem] = []
        self.externalized_outputs: dict[str, ExternalizedOutputRef] = {}
        self.recent_error_signatures: list[str] = []
        self.metrics: RunMetrics = RunMetrics()

    def emit_event(self, event_type: EventType, payload: dict[str, Any] | None = None) -> AgentEvent:
        """Emit a strictly ordered immutable event to the configured EventSink."""
        self._seq_id += 1
        event = AgentEvent(
            task_id=self.task_id,
            seq_id=self._seq_id,
            step_count=self.n_calls,
            event_type=event_type,
            trace_id=self.config.trace_id,
            execution_epoch=self.execution_epoch,
            worker_id=self.worker_id,
            payload=payload or {},
        )
        self.event_sink.emit(event)
        return event

    def build_checkpoint(
        self,
        *,
        status: TaskStatus = TaskStatus.RUNNING,
        pending_approval: PendingApproval | None = None,
        seq_id_override: int | None = None,
    ) -> CheckpointState:
        """Capture a 100% JSON-serializable snapshot of current agent state."""
        checkpoint_id = f"ckpt_{self.n_calls:04d}_{uuid.uuid4().hex[:8]}"
        self.metrics.cost_usd = float(self.cost)
        context_state: dict[str, Any] = {}
        export_ctx = getattr(self.context, "export_state", None)
        if callable(export_ctx):
            context_state = dict(export_ctx())
        context_state["budget_monitor"] = self.budget_monitor.export_state()
        context_state["feedback_advisor"] = self.feedback_advisor.export_state()
        if self.plan_manager.plan is not None:
            context_state["execution_plan"] = self.plan_manager.export_state()
        return CheckpointState(
            task_id=self.task_id,
            checkpoint_id=checkpoint_id,
            parent_checkpoint_id=self.latest_checkpoint_id,
            base_commit=self.base_commit,
            step_count=self.n_calls,
            seq_id=self._seq_id if seq_id_override is None else seq_id_override,
            status=status,
            messages=list(self.messages),
            todo_items=list(self.todo_items),
            externalized_outputs=dict(self.externalized_outputs),
            recent_error_signatures=list(self.recent_error_signatures),
            context_state=context_state,
            pending_approval=pending_approval,
            metrics=self.metrics.model_copy(deep=True),
        )

    def save_checkpoint(
        self,
        *,
        status: TaskStatus = TaskStatus.RUNNING,
        pending_approval: PendingApproval | None = None,
        reserved_trailing_events: int = 1,
    ) -> CheckpointState:
        """Persist checkpoint atomically before emitting CHECKPOINT_SAVED."""
        state = self.build_checkpoint(
            status=status,
            pending_approval=pending_approval,
            seq_id_override=self._seq_id + reserved_trailing_events,
        )
        if self.checkpoint_store is not None:
            self.checkpoint_store.save(state)
        self.latest_checkpoint_id = state.checkpoint_id
        self.emit_event(
            EventType.CHECKPOINT_SAVED,
            {
                "checkpoint_id": state.checkpoint_id,
                "parent_checkpoint_id": state.parent_checkpoint_id,
                "status": state.status.value,
                "step_count": state.step_count,
            },
        )
        return state

    def get_budget_snapshot(self) -> BudgetSnapshot:
        """Compute current step, cost, context-window, and KV-Cache efficiency telemetry."""
        return self.budget_monitor.snapshot(
            step=self.n_calls,
            step_limit=int(self.config.step_limit or 0),
            cost_usd=float(self.cost),
            cost_limit=float(self.config.cost_limit or 0.0),
            total_prompt_tokens=self.metrics.prompt_tokens,
            total_cached_tokens=self.metrics.cached_tokens,
            total_completion_tokens=self.metrics.completion_tokens,
        )

    def _update_token_metrics(self, message: dict[str, Any]) -> None:
        self.metrics.cost_usd = float(self.cost)
        response = message.get("extra", {}).get("response")
        if not isinstance(response, dict):
            return
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return
        self.metrics.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.metrics.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.metrics.cached_tokens += ContextBudgetMonitor.extract_cached_tokens(usage)
        self.budget_monitor.record_turn(usage, step=self.n_calls, cost_usd=float(self.cost))

    def _post_process_tool_output(self, command: str, result: dict[str, Any]) -> dict[str, Any]:
        """Apply Stage 1 output externalization and Doom Loop detection on raw tool results."""
        processed = result
        raw_output_for_doom = str(result.get("output", ""))
        returncode = int(result.get("returncode", -1))

        if self.config.enable_output_externalization:
            processed, ext_ref = self.output_externalizer.externalize(
                processed,
                step_count=self.n_calls,
                sandbox_writer=self._sandbox_writer,
                workspace_root=self.workspace_root,
            )
            if ext_ref is not None:
                self.externalized_outputs[ext_ref.ref_id] = ext_ref
                extra = processed.get("extra") or {}
                original_chars = int(extra.get("original_chars", ext_ref.total_chars))
                compacted_chars = int(extra.get("compacted_chars", len(str(processed.get("output", "")))))
                self.emit_event(
                    EventType.OUTPUT_EXTERNALIZED,
                    {
                        "ref_id": ext_ref.ref_id,
                        "path_in_sandbox": ext_ref.path_in_sandbox,
                        "original_chars": original_chars,
                        "compacted_chars": compacted_chars,
                        "chars_saved": max(0, original_chars - compacted_chars),
                    },
                )

        if self.config.enable_doom_loop_detection:
            alert = self.doom_loop_detector.record_and_check(
                command,
                returncode=returncode,
                output_text=raw_output_for_doom,
            )
            self.recent_error_signatures = self.doom_loop_detector.export_error_signatures()
            if alert.triggered:
                self.metrics.doom_loop_triggers += 1
                self.emit_event(
                    EventType.DOOM_LOOP_DETECTED,
                    {
                        "trigger_type": alert.trigger_type.value if alert.trigger_type else "UNKNOWN",
                        "signature": alert.signature,
                        "count": alert.count,
                    },
                )
                processed = dict(processed)
                base_out = str(processed.get("output", ""))
                processed["output"] = f"{base_out}\n\n{alert.nudge_message}".strip()

        return processed

    @staticmethod
    def _normalize_virtual_command(command: str) -> str:
        """Strip harmless leading `cd <dir> &&` / `cd /d "<dir>" &&` prefixes LLMs prepend to built-in `patchcraft-*` tools."""
        import re

        stripped = command.strip()
        # Strip standard relative/container prefixes unconditionally
        stripped = re.sub(r"^(?:cd\s+(?:\.|/workspace|/repo)\s*(?:&&|;)\s*)+", "", stripped)
        # Strip absolute/quoted `cd (/d)? <path> &&` ONLY when followed by an internal `patchcraft-` virtual command
        m = re.match(
            r'^(?:cd\s+(?:/[dD]\s+)?(?:"[^"]+"|\'[^\']+\'|\S+)\s*(?:&&|;)\s*)+(patchcraft-[a-z-]+(?:\s+.*)?)$',
            stripped,
            re.DOTALL,
        )
        return m.group(1) if m else stripped

    @staticmethod
    def _parse_json_cli_arg(raw: str) -> Any:
        """Parse JSON passed to built-in virtual commands, tolerating bash single/double quotes and heredocs."""
        text = raw.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
            unquoted = text[1:-1].replace("'\\''", "'")
            return json.loads(unquoted)
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            unquoted = text[1:-1].replace('\\"', '"')
            return json.loads(unquoted)
        if "<<" in text and "\n" in text:
            lines = text.splitlines()
            body = "\n".join(lines[1:-1] if len(lines) >= 3 else lines[1:]).strip()
            return json.loads(body)
        return json.loads(text)

    def _run_structured_editor_command(self, stripped_cmd: str) -> dict[str, Any]:
        assert self.file_editor is not None
        try:
            if stripped_cmd.startswith("patchcraft-view "):
                arg = stripped_cmd.removeprefix("patchcraft-view ").strip()
                if arg.startswith("{") or arg.startswith("'{") or arg.startswith('"{'):
                    payload = self._parse_json_cli_arg(arg)
                    path = str(payload["path"]).strip()
                    start = int(payload.get("start_line", payload.get("start", 1)))
                    end = int(payload.get("end_line", payload.get("end", start + 119)))
                else:
                    parts = stripped_cmd.split()
                    path = parts[1].strip("'\"")
                    start = int(parts[2]) if len(parts) > 2 else 1
                    end = int(parts[3]) if len(parts) > 3 else start + 119
                return {"output": self.file_editor.view_range(path, start, end), "returncode": 0, "exception_info": ""}
            if stripped_cmd.startswith("patchcraft-edit "):
                arg = stripped_cmd.removeprefix("patchcraft-edit ").strip()
                # Support both `patchcraft-edit {"path":...,"old_str":...,"new_str":...}`
                # AND `patchcraft-edit <path> '{"old_str":...,"new_str":...}'`
                if arg and arg[0] not in ("{", "'", '"') and " " in arg:
                    pos_path, json_part = arg.split(None, 1)
                    payload = self._parse_json_cli_arg(json_part)
                    if isinstance(payload, dict) and "path" not in payload:
                        payload["path"] = pos_path.strip("'\"")
                else:
                    payload = self._parse_json_cli_arg(arg)
                res = self.file_editor.str_replace(payload["path"], payload["old_str"], payload["new_str"])
                return {"output": res.message, "returncode": 0 if res.ok else 1, "exception_info": ""}
            if stripped_cmd.startswith("patchcraft-create-file "):
                payload = self._parse_json_cli_arg(stripped_cmd.removeprefix("patchcraft-create-file "))
                res = self.file_editor.create_file(
                    payload["path"],
                    payload.get("content", ""),
                    overwrite=bool(payload.get("overwrite", False)),
                )
                return {"output": res.message, "returncode": 0 if res.ok else 1, "exception_info": ""}
            if stripped_cmd.startswith("patchcraft-apply-batch "):
                parsed = self._parse_json_cli_arg(stripped_cmd.removeprefix("patchcraft-apply-batch "))
                edits = parsed.get("edits", []) if isinstance(parsed, dict) else parsed
                fail_on_syntax = bool(parsed.get("fail_on_syntax_error", True)) if isinstance(parsed, dict) else True
                auto_snap_note = ""
                if self.snapshot_manager is not None and self.snapshot_manager.is_git_repo():
                    try:
                        self._batch_snapshot_seq += 1
                        snap_label = f"auto_pre_batch_{self._batch_snapshot_seq}"
                        snap = self.snapshot_manager.save(snap_label)
                        auto_snap_note = f"\n[SNAPSHOT] Saved pre-batch rollback point '{snap.label}' (tree={snap.tree_oid[:12]}). Restore via `patchcraft-snapshot restore {snap.label}` if tests regress."
                    except Exception:
                        auto_snap_note = ""
                batch_res = self.file_editor.apply_batch(edits, fail_on_syntax_error=fail_on_syntax)
                return {"output": batch_res.message + (auto_snap_note if batch_res.ok else ""), "returncode": 0 if batch_res.ok else 1, "exception_info": ""}
            if stripped_cmd.startswith("patchcraft-apply-patch "):
                parsed = self._parse_json_cli_arg(stripped_cmd.removeprefix("patchcraft-apply-patch "))
                diff_txt = parsed.get("diff", "") if isinstance(parsed, dict) else str(parsed)
                fail_on_syntax = bool(parsed.get("fail_on_syntax_error", True)) if isinstance(parsed, dict) else True
                auto_snap_note = ""
                if self.snapshot_manager is not None and self.snapshot_manager.is_git_repo():
                    try:
                        self._batch_snapshot_seq += 1
                        snap_label = f"auto_pre_batch_{self._batch_snapshot_seq}"
                        snap = self.snapshot_manager.save(snap_label)
                        auto_snap_note = f"\n[SNAPSHOT] Saved pre-patch rollback point '{snap.label}' (tree={snap.tree_oid[:12]})."
                    except Exception:
                        auto_snap_note = ""
                patch_res = self.file_editor.apply_unified_diff(diff_txt, fail_on_syntax_error=fail_on_syntax)
                return {"output": patch_res.message + (auto_snap_note if patch_res.ok else ""), "returncode": 0 if patch_res.ok else 1, "exception_info": ""}
            if stripped_cmd == "patchcraft-diff":
                return {"output": self.file_editor.diff_summary(), "returncode": 0, "exception_info": ""}
            if stripped_cmd.startswith("patchcraft-rollback "):
                backup_id = stripped_cmd.removeprefix("patchcraft-rollback ").strip().strip("'\"")
                res = self.file_editor.rollback(backup_id)
                return {"output": res.message, "returncode": 0 if res.ok else 1, "exception_info": ""}
            return {"output": f"Unknown editor command: {stripped_cmd}", "returncode": 2, "exception_info": ""}
        except Exception as exc:
            return {"output": f"[EDITOR ERROR] {exc}", "returncode": 1, "exception_info": str(exc)}

    def _run_snapshot_command(self, stripped_cmd: str) -> dict[str, Any]:
        """Handle `patchcraft-snapshot save|list|diff|restore` commands cleanly."""
        assert self.snapshot_manager is not None
        try:
            if stripped_cmd == "patchcraft-snapshot list":
                return {"output": self.snapshot_manager.format_list(), "returncode": 0, "exception_info": ""}
            if stripped_cmd.startswith("patchcraft-snapshot save "):
                label = stripped_cmd.removeprefix("patchcraft-snapshot save ").strip()
                snap = self.snapshot_manager.save(label)
                self.emit_event(EventType.TOOL_CALL, {"tool_name": "snapshot_save", "label": snap.label, "tree_oid": snap.tree_oid[:12]})
                return {
                    "output": f"[SNAPSHOT SAVED] '{snap.label}' (tree={snap.tree_oid[:12]}, files={snap.files_tracked})",
                    "returncode": 0,
                    "exception_info": "",
                }
            if stripped_cmd.startswith("patchcraft-snapshot diff "):
                label = stripped_cmd.removeprefix("patchcraft-snapshot diff ").strip()
                diff_text = self.snapshot_manager.diff_since(label)
                return {
                    "output": diff_text or f"[SNAPSHOT DIFF] Working tree matches snapshot '{label}' (no changes).",
                    "returncode": 0,
                    "exception_info": "",
                }
            if stripped_cmd.startswith("patchcraft-snapshot restore "):
                label = stripped_cmd.removeprefix("patchcraft-snapshot restore ").strip()
                snap = self.snapshot_manager.restore(label)
                self.emit_event(EventType.TOOL_CALL, {"tool_name": "snapshot_restore", "label": snap.label, "tree_oid": snap.tree_oid[:12]})
                return {
                    "output": f"[SNAPSHOT RESTORED] Working tree reverted to '{snap.label}' (tree={snap.tree_oid[:12]}).",
                    "returncode": 0,
                    "exception_info": "",
                }
            return {
                "output": "[SNAPSHOT ERROR] Usage: patchcraft-snapshot <save|list|diff|restore> [label]",
                "returncode": 2,
                "exception_info": "",
            }
        except Exception as exc:
            return {"output": f"[SNAPSHOT ERROR] {exc}", "returncode": 1, "exception_info": str(exc)}

    def _run_plan_command(self, stripped_cmd: str) -> dict[str, Any]:
        """Manage persistent structured ExecutionPlan (`patchcraft-plan set|step|show|check`)."""
        try:
            if stripped_cmd in ("patchcraft-plan", "patchcraft-plan show"):
                return {"output": self.plan_manager.format_plan(), "returncode": 0, "exception_info": ""}

            if stripped_cmd == "patchcraft-plan check":
                touched: list[str] = []
                if self.workspace_root is not None:
                    touched = SubmissionGuard(
                        self.workspace_root, SubmissionGuardConfig(enabled=True)
                    )._detect_touched_files()
                drift = self.plan_manager.check_drift(touched)
                self.emit_event(
                    EventType.TOOL_CALL,
                    {
                        "tool_name": "plan_check",
                        "has_drift": drift["has_drift"],
                        "unplanned_files": drift["unplanned_files"],
                    },
                )
                return {
                    "output": self.plan_manager.format_drift_report(touched),
                    "returncode": 0,
                    "exception_info": "",
                }

            if stripped_cmd.startswith("patchcraft-plan set "):
                raw = self._parse_json_cli_arg(stripped_cmd.removeprefix("patchcraft-plan set "))
                if not isinstance(raw, dict):
                    raise ValueError("patchcraft-plan set requires a JSON object.")
                plan = self.plan_manager.set_plan(
                    hypothesis=str(raw.get("hypothesis", "")),
                    target_files=list(raw.get("target_files") or []),
                    verification_command=str(raw.get("verification_command", "")),
                    steps=list(raw.get("steps") or []),
                )
                self.emit_event(
                    EventType.METRIC_UPDATE,
                    {
                        "kind": "execution_plan",
                        "target_files": plan.target_files,
                        "total_steps": len(plan.steps),
                    },
                )
                return {"output": self.plan_manager.format_plan(), "returncode": 0, "exception_info": ""}

            if stripped_cmd.startswith("patchcraft-plan step "):
                raw = self._parse_json_cli_arg(stripped_cmd.removeprefix("patchcraft-plan step "))
                if not isinstance(raw, dict):
                    raise ValueError("patchcraft-plan step requires a JSON object with step_id and status.")
                self.plan_manager.update_step(
                    str(raw.get("step_id", "")),
                    str(raw.get("status", "")),
                    evidence=str(raw.get("evidence", "")),
                )
                return {"output": self.plan_manager.format_plan(), "returncode": 0, "exception_info": ""}

            return {"output": f"Unknown plan command: {stripped_cmd}", "returncode": 2, "exception_info": ""}
        except Exception as exc:
            return {"output": f"[PLAN ERROR] {exc}", "returncode": 1, "exception_info": str(exc)}

    def _run_todo_command(self, stripped_cmd: str) -> dict[str, Any]:
        """Manage persistent CheckpointState.todo_items (`patchcraft-todo set|update|list`)."""
        try:
            if stripped_cmd == "patchcraft-todo list":
                if not self.todo_items:
                    return {"output": "[TODO PLAN] (empty)", "returncode": 0, "exception_info": ""}
                lines = [f"- [{t.status.value}] ({t.id}) {t.content}" for t in self.todo_items]
                return {"output": "[TODO PLAN]\n" + "\n".join(lines), "returncode": 0, "exception_info": ""}

            if stripped_cmd.startswith("patchcraft-todo set "):
                items_raw = self._parse_json_cli_arg(stripped_cmd.removeprefix("patchcraft-todo set "))
                if not isinstance(items_raw, list):
                    raise ValueError("patchcraft-todo set requires a JSON array of TodoItem objects.")
                self.todo_items = [TodoItem.model_validate(item) for item in items_raw]
                self._emit_todo_progress()
                lines = [f"- [{t.status.value}] ({t.id}) {t.content}" for t in self.todo_items]
                return {"output": f"[TODO PLAN UPDATED: {len(self.todo_items)} items]\n" + "\n".join(lines), "returncode": 0, "exception_info": ""}

            if stripped_cmd.startswith("patchcraft-todo update "):
                parts = stripped_cmd.removeprefix("patchcraft-todo update ").strip().split()
                if len(parts) < 2:
                    raise ValueError("Usage: patchcraft-todo update <id> <pending|in_progress|done|blocked>")
                item_id, new_status_raw = parts[0], parts[1]
                new_status = TodoStatus(new_status_raw)
                matched = False
                for item in self.todo_items:
                    if item.id == item_id:
                        item.status = new_status
                        matched = True
                        break
                if not matched:
                    raise KeyError(f"Todo item '{item_id}' not found.")
                self._emit_todo_progress()
                lines = [f"- [{t.status.value}] ({t.id}) {t.content}" for t in self.todo_items]
                return {"output": f"[TODO UPDATED: {item_id} -> {new_status.value}]\n" + "\n".join(lines), "returncode": 0, "exception_info": ""}

            return {"output": f"Unknown todo command: {stripped_cmd}", "returncode": 2, "exception_info": ""}
        except Exception as exc:
            return {"output": f"[TODO ERROR] {exc}", "returncode": 1, "exception_info": str(exc)}

    def _emit_todo_progress(self) -> None:
        done_count = sum(1 for t in self.todo_items if t.status == TodoStatus.DONE)
        self.emit_event(
            EventType.METRIC_UPDATE,
            {
                "kind": "todo_plan",
                "total_todos": len(self.todo_items),
                "completed_todos": done_count,
                "todo_items": [t.model_dump(mode="json") for t in self.todo_items],
            },
        )

    def query(self) -> dict:
        message = super().query()
        self._update_token_metrics(message)
        self.emit_event(
            EventType.THOUGHT,
            {
                "content": message.get("content") or "",
                "n_actions": len(message.get("extra", {}).get("actions", [])),
                "cost_usd": message.get("extra", {}).get("cost", 0.0),
            },
        )
        return message

    def get_openai_tool_schemas(self, *, names: list[str] | None = None) -> list[dict[str, Any]]:
        """Return OpenAI/DeepSeek-compatible strict JSON Schema function-calling definitions."""
        return self.native_tools.to_openai_tools(names=names)

    def execute_actions(self, message: dict) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        outputs: list[dict[str, Any]] = []

        for action in actions:
            tool_name = str(action.get("tool_name", "bash"))
            command = str(action.get("command", ""))

            # Native JSON Function Calling bridge: validate against Draft 2020-12 JSON Schema
            # and translate into canonical PatchCraft actions so PolicyGuard/HITL/EventSink stay uniform.
            if tool_name != "bash" and self.native_tools.has_tool(tool_name):
                try:
                    raw_args_val = action.get("arguments")
                    if isinstance(raw_args_val, str):
                        parsed_args = json.loads(raw_args_val)
                    elif isinstance(raw_args_val, dict):
                        parsed_args = raw_args_val
                    else:
                        parsed_args = {k: v for k, v in action.items() if k not in ("tool_name", "command") and v is not None}
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                    translated = self.native_tools.translate_to_action(tool_name, parsed_args)
                    action = translated
                    tool_name = str(translated.get("tool_name", "bash"))
                    command = str(translated.get("command", ""))
                except Exception as exc:
                    self.emit_event(EventType.TOOL_RESULT, {"tool_name": tool_name, "returncode": 2, "error": str(exc)})
                    outputs.append({"output": f"[TOOL VALIDATION ERROR] {exc}", "returncode": 2, "exception_info": str(exc)})
                    continue

            # Stage 1 M4: Intercept isolated read-only subagent exploration
            explore_query = (
                str(action.get("query", "")).strip()
                if tool_name == "explore_subagent"
                else parse_explore_command(command)
            )
            if self.config.enable_subagent and explore_query:
                self.emit_event(EventType.SUBAGENT_STARTED, {"query": explore_query})
                report = self.subagent_runner.explore(explore_query)
                self.cost += report.cost_usd
                self.metrics.cost_usd = float(self.cost)
                self.emit_event(
                    EventType.SUBAGENT_FINISHED,
                    {
                        "subagent_id": report.subagent_id,
                        "exit_status": report.exit_status,
                        "steps_used": report.steps_used,
                        "cost_usd": report.cost_usd,
                        "blocked_commands": len(report.blocked_commands),
                    },
                )
                outputs.append(
                    {
                        "output": report.to_observation_text(),
                        "returncode": 0,
                        "exception_info": "",
                    }
                )
                continue

            # Stage 1 M4: Intercept progressive MCP tool search
            search_query = (
                str(action.get("query", "")).strip()
                if tool_name == "search_mcp_tools"
                else parse_tool_search_command(command)
            )
            if self.config.enable_mcp_tool_search and self.tool_registry is not None and search_query:
                top_k = int(action.get("top_k", 5))
                hits = self.tool_registry.search(search_query, top_k=top_k)
                payload_text = json.dumps([h.model_dump(mode="json") for h in hits], indent=2)
                self.emit_event(
                    EventType.TOOL_CALL,
                    {"tool_name": "search_mcp_tools", "query": search_query, "hits": len(hits)},
                )
                outputs.append(
                    {
                        "output": f"[MCP TOOL SEARCH RESULTS: {len(hits)} hits]\n{payload_text}",
                        "returncode": 0,
                        "exception_info": "",
                    }
                )
                continue

            vcmd = self._normalize_virtual_command(command)

            # Stage 1 M4: Intercept live MCP tool invocation (`patchcraft-mcp-call <qualified_name> <json_args>`)
            if self.config.enable_mcp_tool_search and self.tool_registry is not None and vcmd.startswith("patchcraft-mcp-call "):
                try:
                    parsed_call = parse_mcp_call_command(vcmd)
                    assert parsed_call is not None
                    qname, mcp_args = parsed_call
                    self.emit_event(EventType.TOOL_CALL, {"tool_name": qname, "arguments": mcp_args})
                    mcp_res = self.tool_registry.invoke(qname, mcp_args)
                    rendered_res = mcp_res if isinstance(mcp_res, str) else json.dumps(mcp_res, ensure_ascii=False, indent=2)
                    self.emit_event(EventType.TOOL_RESULT, {"tool_name": qname, "returncode": 0})
                    outputs.append({"output": rendered_res, "returncode": 0, "exception_info": ""})
                except Exception as exc:
                    self.emit_event(EventType.TOOL_RESULT, {"tool_name": "mcp_call", "returncode": 1, "error": str(exc)})
                    outputs.append({"output": f"[MCP CALL ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and vcmd.startswith("patchcraft-localize-error "):
                from patchcraft.codebase.failure_parser import FailureDiagnosticsParser

                rel_log = vcmd.removeprefix("patchcraft-localize-error ").strip().strip("'\"")
                try:
                    target = (self.workspace_root / rel_log.lstrip("/\\")).resolve()
                    target.relative_to(self.workspace_root.resolve())
                    if not target.is_file():
                        outputs.append({"output": f"[LOCALIZE ERROR] Log file not found: {rel_log}", "returncode": 1, "exception_info": ""})
                    elif target.stat().st_size > 5 * 1024 * 1024:
                        outputs.append({"output": f"[LOCALIZE ERROR] Log file exceeds 5MB limit: {rel_log}", "returncode": 1, "exception_info": ""})
                    else:
                        diag = FailureDiagnosticsParser(self.workspace_root).parse(target.read_text(encoding="utf-8", errors="replace"))
                        text_out = diag.format_compact(max_frames=12) or "[LOCALIZE ERROR] No structured compiler/test frames detected."
                        self.emit_event(EventType.TOOL_CALL, {"tool_name": "localize_error", "log_path": rel_log, "frames": len(diag.frames)})
                        outputs.append({"output": text_out, "returncode": 0, "exception_info": ""})
                except ValueError:
                    outputs.append({"output": f"[LOCALIZE ERROR] Refused path outside workspace: {rel_log}", "returncode": 1, "exception_info": ""})
                continue

            # Stage 1 M4: Intercept Tree-sitter symbol definition, reference navigation & affected test selector
            if self.test_selector is not None and (
                vcmd == "patchcraft-select-tests"
                or vcmd.startswith("patchcraft-select-tests ")
            ):
                arg_str = vcmd.removeprefix("patchcraft-select-tests").strip()
                explicit = [tok.strip("'\"") for tok in arg_str.split() if tok.strip()] if arg_str else None
                sel = self.test_selector.select(explicit)
                self.emit_event(
                    EventType.TOOL_CALL,
                    {
                        "tool_name": "select_tests",
                        "changed_count": len(sel.changed_files),
                        "selected_count": len(sel.selected_tests),
                    },
                )
                outputs.append({"output": sel.format_text(), "returncode": 0, "exception_info": ""})
                continue

            if self.workspace_root is not None and vcmd.startswith("patchcraft-outline "):
                from patchcraft.codebase.symbol_reader import SymbolContextReader

                rel_target = vcmd.removeprefix("patchcraft-outline ").strip().strip("'\"")
                try:
                    outline_summary = SymbolContextReader(self.workspace_root).outline_file(rel_target)
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {
                            "tool_name": "outline_file",
                            "path": outline_summary.rel_path,
                            "symbols": len(outline_summary.symbols),
                            "reduction_pct": outline_summary.reduction_pct,
                        },
                    )
                    outputs.append({"output": outline_summary.format_text(), "returncode": 0, "exception_info": ""})
                except (ValueError, FileNotFoundError) as exc:
                    outputs.append({"output": f"[OUTLINE FILE ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and vcmd == "patchcraft-review":
                import subprocess as _sp

                from patchcraft.guards.patch_reviewer import SemanticPatchReviewer

                diff_proc = _sp.run(
                    ["git", "diff"],
                    cwd=str(self.workspace_root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                review_rep = SemanticPatchReviewer().review_diff(
                    diff_proc.stdout,
                    repo_root=self.workspace_root,
                    disallow_test_edits=self.config.submission_guard.disallow_test_edits,
                )
                self.emit_event(
                    EventType.TOOL_CALL,
                    {
                        "tool_name": "review_patch",
                        "verdict": review_rep.verdict,
                        "score": review_rep.score,
                        "findings": len(review_rep.findings),
                    },
                )
                outputs.append(
                    {
                        "output": review_rep.format_text(),
                        "returncode": 0 if review_rep.verdict != "BLOCK" else 1,
                        "exception_info": "",
                    }
                )
                continue

            if self.workspace_root is not None and vcmd.startswith("patchcraft-read-symbol "):
                from patchcraft.codebase.symbol_reader import SymbolContextReader

                q = vcmd.removeprefix("patchcraft-read-symbol ").strip().strip("'\"")
                max_m = max(1, min(10, int(action.get("max_matches", 3))))
                try:
                    slices = SymbolContextReader(self.workspace_root).read_symbol(q, max_matches=max_m)
                    self.emit_event(EventType.TOOL_CALL, {"tool_name": "read_symbol", "query": q, "hits": len(slices)})
                    outputs.append({"output": SymbolContextReader.format_slices(slices, q), "returncode": 0 if slices else 1, "exception_info": ""})
                except ValueError as exc:
                    outputs.append({"output": f"[READ SYMBOL ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.codebase_search is not None and (
                tool_name == "grep_code" or vcmd.startswith("patchcraft-grep ")
            ):
                import shlex

                try:
                    if tool_name == "grep_code":
                        g_pat = str(action.get("pattern", ""))
                        g_glob = str(action.get("glob", ""))
                        g_regex = bool(action.get("regex", False))
                        g_case = bool(action.get("case_sensitive", True))
                        g_limit = int(action.get("limit", 30))
                    else:
                        toks = shlex.split(vcmd.removeprefix("patchcraft-grep ").strip())
                        g_glob, g_regex, g_case, g_limit = "", False, True, 30
                        pos_parts: list[str] = []
                        idx_t = 0
                        while idx_t < len(toks):
                            tok = toks[idx_t]
                            if tok in ("--glob", "-g") and idx_t + 1 < len(toks):
                                g_glob = toks[idx_t + 1]
                                idx_t += 2
                            elif tok in ("--regex", "-E"):
                                g_regex = True
                                idx_t += 1
                            elif tok in ("--ignore-case", "-i"):
                                g_case = False
                                idx_t += 1
                            elif tok in ("--limit", "-n") and idx_t + 1 < len(toks):
                                g_limit = int(toks[idx_t + 1])
                                idx_t += 2
                            else:
                                pos_parts.append(tok)
                                idx_t += 1
                        g_pat = " ".join(pos_parts).strip()
                    hits = self.codebase_search.grep(
                        g_pat,
                        regex=g_regex,
                        case_sensitive=g_case,
                        glob_pattern=g_glob,
                        limit=g_limit,
                    )
                    self.emit_event(EventType.TOOL_CALL, {"tool_name": "grep_code", "pattern": g_pat, "hits": len(hits)})
                    outputs.append({"output": CodebaseSearchIndex.format_grep_hits(hits, g_pat), "returncode": 0, "exception_info": ""})
                except ValueError as exc:
                    outputs.append({"output": f"[GREP CODE ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.codebase_search is not None and vcmd.startswith(("patchcraft-find-symbol ", "patchcraft-find-refs ")):
                if vcmd.startswith("patchcraft-find-symbol "):
                    q = vcmd.removeprefix("patchcraft-find-symbol ").strip().strip("'\"")
                    hits = self.codebase_search.find_definitions(q)
                    self.emit_event(EventType.TOOL_CALL, {"tool_name": "find_symbol", "query": q, "hits": len(hits)})
                    outputs.append({"output": CodebaseSearchIndex.format_definitions(hits, q), "returncode": 0, "exception_info": ""})
                else:
                    sym = vcmd.removeprefix("patchcraft-find-refs ").strip().strip("'\"")
                    refs = self.codebase_search.find_references(sym)
                    self.emit_event(EventType.TOOL_CALL, {"tool_name": "find_refs", "symbol": sym, "hits": len(refs)})
                    outputs.append({"output": CodebaseSearchIndex.format_references(refs, sym), "returncode": 0, "exception_info": ""})
                continue

            # Stage 1 M4: Intercept non-destructive Git workspace snapshots (`patchcraft-snapshot save|list|diff|restore`)
            if self.snapshot_manager is not None and (
                vcmd == "patchcraft-snapshot list" or vcmd.startswith("patchcraft-snapshot ")
            ):
                snap_out = self._run_snapshot_command(vcmd)
                outputs.append(snap_out)
                continue

            # Stage 1 M4: Intercept persistent Todo execution planner (`patchcraft-todo set|update|list`)
            if vcmd == "patchcraft-todo list" or vcmd.startswith("patchcraft-todo "):
                todo_out = self._run_todo_command(vcmd)
                outputs.append(todo_out)
                continue

            if vcmd in ("patchcraft-plan", "patchcraft-plan show", "patchcraft-plan check") or vcmd.startswith(
                ("patchcraft-plan set ", "patchcraft-plan step ")
            ):
                plan_out = self._run_plan_command(vcmd)
                outputs.append(plan_out)
                continue

            if vcmd == "patchcraft-status":
                snap = self.get_budget_snapshot()
                self.emit_event(
                    EventType.TOOL_CALL,
                    {"tool_name": "budget_status", "pressure": snap.pressure_level, "kv_cache_hit_pct": snap.kv_cache_hit_pct},
                )
                outputs.append(
                    {
                        "output": self.budget_monitor.format_status_report(snap),
                        "returncode": 0,
                        "exception_info": "",
                    }
                )
                continue

            if self.workspace_root is not None and vcmd.startswith("patchcraft-rename-symbol "):
                from patchcraft.tools.renamer import AstSymbolRenamer

                try:
                    spec = self._parse_json_cli_arg(vcmd.removeprefix("patchcraft-rename-symbol "))
                    if not isinstance(spec, dict):
                        raise ValueError("patchcraft-rename-symbol requires a JSON object with old_name and new_name.")
                    dry_flag = bool(spec.get("dry_run", False))
                    if not dry_flag:
                        eval_res = self.policy_guard.evaluate(vcmd)
                        if eval_res.verdict == PolicyVerdict.DENY:
                            outputs.append({"output": f"[POLICY DENIED] {eval_res.reason}", "returncode": 126, "exception_info": "PolicyDenied"})
                            continue
                        if self.snapshot_manager is not None:
                            self._batch_snapshot_seq += 1
                            try:
                                self.snapshot_manager.save(f"auto_pre_batch_{self._batch_snapshot_seq}")
                            except Exception:
                                pass
                    ren_res = AstSymbolRenamer(self.workspace_root).rename(
                        str(spec.get("old_name", "")),
                        str(spec.get("new_name", "")),
                        scope_glob=str(spec.get("scope_glob", "")),
                        dry_run=dry_flag,
                    )
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {
                            "tool_name": "rename_symbol",
                            "old_name": ren_res.old_name,
                            "new_name": ren_res.new_name,
                            "dry_run": ren_res.dry_run,
                            "occurrences": ren_res.total_occurrences,
                            "files": len(ren_res.files_changed),
                        },
                    )
                    outputs.append(
                        {
                            "output": ren_res.format_text(),
                            "returncode": 0 if ren_res.ok else 1,
                            "exception_info": "",
                        }
                    )
                except Exception as exc:
                    outputs.append({"output": f"[RENAME SYMBOL ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and vcmd.startswith("patchcraft-call-graph "):
                from patchcraft.codebase.call_graph import AstCallGraphAnalyzer

                try:
                    raw_arg = vcmd.removeprefix("patchcraft-call-graph ").strip()
                    if raw_arg.startswith("{"):
                        spec = self._parse_json_cli_arg(raw_arg)
                        if not isinstance(spec, dict) or not str(spec.get("symbol", "")).strip():
                            raise ValueError("patchcraft-call-graph JSON requires non-empty 'symbol'.")
                        cg_sym = str(spec["symbol"]).strip()
                        cg_dir = str(spec.get("direction", "both"))
                        cg_depth = int(spec.get("depth", 2))
                        cg_tests = bool(spec.get("include_tests", False))
                    else:
                        cg_sym = raw_arg.strip("'\"")
                        cg_dir = "both"
                        cg_depth = 2
                        cg_tests = False
                    cg_rep = AstCallGraphAnalyzer(self.workspace_root, include_tests=cg_tests).analyze(
                        cg_sym,
                        direction=cg_dir,
                        max_depth=cg_depth,
                    )
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {
                            "tool_name": "call_graph",
                            "symbol": cg_rep.target_symbol,
                            "direction": cg_rep.direction,
                            "depth": cg_rep.max_depth,
                            "upstream_edges": len(cg_rep.upstream_hops),
                            "downstream_edges": len(cg_rep.downstream_hops),
                            "impacted_files": len(cg_rep.impacted_files),
                        },
                    )
                    outputs.append({"output": cg_rep.format_text(), "returncode": 0, "exception_info": ""})
                except Exception as exc:
                    outputs.append({"output": f"[CALL GRAPH ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and (vcmd == "patchcraft-churn-risk" or vcmd.startswith("patchcraft-churn-risk ")):
                from patchcraft.codebase.churn_risk import GitChurnRiskAnalyzer

                try:
                    raw_arg = vcmd.removeprefix("patchcraft-churn-risk").strip()
                    days, top_n = 90, 12
                    if raw_arg.startswith("{"):
                        spec = self._parse_json_cli_arg(raw_arg)
                        if isinstance(spec, dict):
                            days = int(spec.get("days", 90))
                            top_n = int(spec.get("top_n", 12))
                    cr_rep = GitChurnRiskAnalyzer(self.workspace_root).analyze(days=days, top_n=top_n)
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {
                            "tool_name": "git_churn_risk",
                            "days": cr_rep.window_days,
                            "commits_analyzed": cr_rep.commits_analyzed,
                            "hotspots": len(cr_rep.hotspots),
                        },
                    )
                    outputs.append({"output": cr_rep.format_text(top_n=top_n), "returncode": 0, "exception_info": ""})
                except Exception as exc:
                    outputs.append({"output": f"[CHURN RISK ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and (vcmd == "patchcraft-check-breaking" or vcmd.startswith("patchcraft-check-breaking ")):
                from patchcraft.guards.breaking_changes import ApiBreakingChangeDetector

                try:
                    base_ref = vcmd.removeprefix("patchcraft-check-breaking").strip() or "HEAD"
                    bc_rep = ApiBreakingChangeDetector().check_working_tree(self.workspace_root, base_ref=base_ref)
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {
                            "tool_name": "check_breaking_changes",
                            "files_checked": bc_rep.files_checked,
                            "breaking_count": bc_rep.breaking_count,
                            "clean": bc_rep.clean,
                        },
                    )
                    outputs.append(
                        {
                            "output": bc_rep.format_text(),
                            "returncode": 0 if bc_rep.clean else 1,
                            "exception_info": "",
                        }
                    )
                except Exception as exc:
                    outputs.append({"output": f"[BREAKING CHECK ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and (vcmd == "patchcraft-complexity" or vcmd.startswith("patchcraft-complexity ")):
                from patchcraft.codebase.complexity import CodeComplexityAnalyzer

                try:
                    raw_arg = vcmd.removeprefix("patchcraft-complexity").strip()
                    max_cc, diff_only = 15, True
                    if raw_arg.startswith("{"):
                        spec = self._parse_json_cli_arg(raw_arg)
                        if isinstance(spec, dict):
                            max_cc = int(spec.get("max_cc", 15))
                            diff_only = bool(spec.get("diff_only", True))
                    cc_rep = CodeComplexityAnalyzer(self.workspace_root).analyze_repo(max_cc=max_cc, diff_only=diff_only)
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {"tool_name": "code_complexity", "files": cc_rep.files_scanned, "violations": len(cc_rep.violations)},
                    )
                    outputs.append({"output": cc_rep.format_text(), "returncode": 0 if cc_rep.passed else 1, "exception_info": ""})
                except Exception as exc:
                    outputs.append({"output": f"[COMPLEXITY ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and (vcmd == "patchcraft-hygiene" or vcmd.startswith("patchcraft-hygiene ")):
                from patchcraft.guards.patch_hygiene import PatchHygieneChecker

                try:
                    strict = "--strict" in vcmd
                    hy_rep = PatchHygieneChecker().check_working_tree(self.workspace_root, strict_warnings=strict)
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {"tool_name": "check_patch_hygiene", "errors": hy_rep.error_count, "warnings": hy_rep.warning_count},
                    )
                    outputs.append({"output": hy_rep.format_text(), "returncode": 0 if hy_rep.clean else 1, "exception_info": ""})
                except Exception as exc:
                    outputs.append({"output": f"[HYGIENE ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            if self.workspace_root is not None and vcmd.startswith("patchcraft-lint "):
                from patchcraft.codebase.lsp_diagnostics import StaticDiagnosticsEngine

                try:
                    rel_target = vcmd.removeprefix("patchcraft-lint ").strip().strip("'\"")
                    target_file = (self.workspace_root / rel_target).resolve()
                    lint_rep = StaticDiagnosticsEngine(self.workspace_root).diagnose_file(target_file)
                    self.emit_event(
                        EventType.TOOL_CALL,
                        {
                            "tool_name": "static_diagnostics",
                            "file": rel_target,
                            "errors": lint_rep.error_count,
                            "warnings": lint_rep.warning_count,
                        },
                    )
                    outputs.append({"output": lint_rep.format_text(), "returncode": 0 if lint_rep.clean else 1, "exception_info": ""})
                except Exception as exc:
                    outputs.append({"output": f"[LINT ERROR] {exc}", "returncode": 1, "exception_info": str(exc)})
                continue

            # Stage 1 M4: Intercept StructuredFileEditor virtual commands (patchcraft-view / edit / apply-batch / diff / rollback)
            if self.file_editor is not None and (
                vcmd == "patchcraft-diff"
                or vcmd.startswith(
                    (
                        "patchcraft-view ",
                        "patchcraft-edit ",
                        "patchcraft-create-file ",
                        "patchcraft-apply-batch ",
                        "patchcraft-apply-patch ",
                        "patchcraft-rollback ",
                    )
                )
            ):
                ed_eval = self.policy_guard.evaluate(command)
                if ed_eval.verdict == PolicyVerdict.DENY:
                    outputs.append({"output": f"[POLICY DENIED] {ed_eval.reason}", "returncode": 126, "exception_info": "PolicyDenied"})
                    continue
                if ed_eval.verdict == PolicyVerdict.REQUIRE_APPROVAL:
                    approval_id = f"appr_{uuid.uuid4().hex[:12]}"
                    pending = PendingApproval(
                        approval_id=approval_id,
                        tool_name="structured_editor",
                        command=command,
                        risk_reason=ed_eval.reason,
                        raw_action=dict(action),
                    )
                    ckpt = self.save_checkpoint(
                        status=TaskStatus.WAITING_APPROVAL,
                        pending_approval=pending,
                        reserved_trailing_events=2,
                    )
                    self.emit_event(
                        EventType.APPROVAL_REQUIRED,
                        {
                            "approval_id": approval_id,
                            "checkpoint_id": ckpt.checkpoint_id,
                            "tool_name": "structured_editor",
                            "command": command,
                            "risk_reason": ed_eval.reason,
                        },
                    )
                    raise ApprovalRequired(
                        approval_id=approval_id,
                        checkpoint_id=ckpt.checkpoint_id,
                        command=command,
                        risk_reason=ed_eval.reason,
                    )
                editor_output = self._run_structured_editor_command(vcmd)
                if editor_output.get("returncode") == 0 and not vcmd.startswith(("patchcraft-view ", "patchcraft-diff")):
                    self._consecutive_bash_commands.clear()
                    self.doom_loop_detector.reset_command_streak()
                    self.feedback_advisor.mark_workspace_edited(self.workspace_root)
                    self.feedback_advisor.record_action(vcmd[:160])
                self.emit_event(
                    EventType.TOOL_RESULT,
                    {"tool_name": "structured_editor", "returncode": editor_output["returncode"]},
                )
                outputs.append(editor_output)
                continue

            evaluation = self.policy_guard.evaluate(command)

            self.emit_event(
                EventType.TOOL_CALL,
                {
                    "tool_name": tool_name,
                    "command": command,
                    "verdict": evaluation.verdict.value,
                },
            )

            if evaluation.verdict == PolicyVerdict.DENY:
                blocked_output = {
                    "output": f"[POLICY DENIED] {evaluation.reason}",
                    "returncode": 126,
                    "exception_info": "PolicyDenied",
                }
                self.emit_event(
                    EventType.TOOL_RESULT,
                    {
                        "tool_name": tool_name,
                        "returncode": 126,
                        "blocked": True,
                        "reason": evaluation.reason,
                    },
                )
                outputs.append(blocked_output)
                continue

            if evaluation.verdict == PolicyVerdict.REQUIRE_APPROVAL:
                approval_id = f"appr_{uuid.uuid4().hex[:12]}"
                pending = PendingApproval(
                    approval_id=approval_id,
                    tool_name=tool_name,
                    command=command,
                    risk_reason=evaluation.reason,
                    raw_action=dict(action),
                )
                ckpt = self.save_checkpoint(
                    status=TaskStatus.WAITING_APPROVAL,
                    pending_approval=pending,
                    reserved_trailing_events=2,
                )
                self.emit_event(
                    EventType.APPROVAL_REQUIRED,
                    {
                        "approval_id": approval_id,
                        "checkpoint_id": ckpt.checkpoint_id,
                        "tool_name": tool_name,
                        "command": command,
                        "risk_reason": evaluation.reason,
                    },
                )
                raise ApprovalRequired(
                    approval_id=approval_id,
                    checkpoint_id=ckpt.checkpoint_id,
                    command=command,
                    risk_reason=evaluation.reason,
                )

            if (
                self.config.enable_doom_loop_detection
                and "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in command
                and len(self._consecutive_bash_commands) >= 2
            ):
                norm_candidate = DoomLoopDetector.normalize_command(command)
                prev1 = DoomLoopDetector.normalize_command(self._consecutive_bash_commands[-1])
                prev2 = DoomLoopDetector.normalize_command(self._consecutive_bash_commands[-2])
                exact_repeat = prev1 == norm_candidate and prev2 == norm_candidate
                sim_1 = DoomLoopDetector.command_similarity(prev1, norm_candidate)
                sim_2 = DoomLoopDetector.command_similarity(prev2, prev1)
                near_repeat = (
                    not exact_repeat
                    and len(norm_candidate) >= 16
                    and len(prev1) >= 16
                    and len(prev2) >= 16
                    and min(sim_1, sim_2) >= self.doom_loop_detector.config.near_duplicate_similarity
                )
                if exact_repeat or near_repeat:
                    self.metrics.doom_loop_triggers += 1
                    trigger_label = (
                        "IDENTICAL_COMMAND_CIRCUIT_BREAKER"
                        if exact_repeat
                        else "NEAR_DUPLICATE_COMMAND_CIRCUIT_BREAKER"
                    )
                    self.emit_event(
                        EventType.DOOM_LOOP_DETECTED,
                        {
                            "trigger_type": trigger_label,
                            "command_preview": command.strip()[:120],
                            "similarity": round(min(sim_1, sim_2), 3),
                            "circuit_broken": True,
                        },
                    )
                    reason_phrase = (
                        "the exact same command"
                        if exact_repeat
                        else f"a near-duplicate incremental command (similarity={min(sim_1, sim_2) * 100:.0f}%)"
                    )
                    outputs.append(
                        {
                            "output": (
                                f"[DOOM LOOP WARNING / CIRCUIT BREAKER] Refused to re-execute {reason_phrase} "
                                "for a 3rd consecutive turn without modifying any files. You already have its output above. "
                                "STOP repeating read/probe commands and apply your code fix now (e.g. via `patchcraft-edit`), "
                                "run pytest to verify, or submit."
                            ),
                            "returncode": 125,
                            "exception_info": "DoomLoopCircuitBreaker",
                        }
                    )
                    continue

            try:
                self._executed_commands.append(command)
                self._consecutive_bash_commands.append(command)
                if len(self._consecutive_bash_commands) > 12:
                    self._consecutive_bash_commands = self._consecutive_bash_commands[-12:]
                raw_result = self.env.execute(action)
            except Submitted:
                blocked_obs = self._enforce_submission_guard(tool_name)
                if blocked_obs is not None:
                    outputs.append(blocked_obs)
                    continue
                self.emit_event(
                    EventType.TOOL_RESULT,
                    {"tool_name": tool_name, "returncode": 0, "submitted": True},
                )
                raise

            processed_result = self._post_process_tool_output(command, raw_result)
            # D1 & F37/F38/F52: Sync workspace diff fingerprint after shell actions and record causal replanning trace
            ws_changed = False
            if self.workspace_root is not None:
                ws_changed = self.feedback_advisor.sync_workspace(self.workspace_root, note="shell_action")
                if ws_changed:
                    self._consecutive_bash_commands.clear()
                    self.doom_loop_detector.reset_command_streak()
            if ws_changed or not FeedbackReplanAdvisor.is_test_or_build_command(command):
                self.feedback_advisor.record_action(command[:160])

            prev_closed_count = sum(
                1 for tr in self.feedback_advisor.replan_transitions if tr.outcome_returncode is not None
            )
            fb_decision = self.feedback_advisor.observe(
                command,
                returncode=int(processed_result.get("returncode", 0) or 0),
                output_text=str(raw_result.get("output", "")),
                workspace_root=self.workspace_root,
                step_count=self.n_calls,
                cost_usd=self.metrics.cost_usd,
            )
            closed_transitions = [
                tr for tr in self.feedback_advisor.replan_transitions if tr.outcome_returncode is not None
            ]
            if len(closed_transitions) > prev_closed_count:
                self.emit_event(
                    EventType.METRIC_UPDATE,
                    {
                        "kind": "replan_outcome",
                        **closed_transitions[-1].to_dict(),
                    },
                )
            if fb_decision is not None:
                processed_result = dict(processed_result)
                processed_result["output"] = (
                    f"{processed_result.get('output', '')}\n\n{fb_decision.advisory}".lstrip()
                )
                self.emit_event(
                    EventType.METRIC_UPDATE,
                    {
                        "kind": "test_feedback",
                        "category": fb_decision.category,
                        "recommended_action": fb_decision.recommended_action,
                        "consecutive_same_failures": fb_decision.consecutive_same_failures,
                        "failed_command": fb_decision.failed_command,
                        "prev_signature": fb_decision.prev_signature,
                        "current_signature": fb_decision.current_signature,
                        "workspace_revision": fb_decision.workspace_revision,
                        "content_fingerprint": fb_decision.content_fingerprint,
                        "check_kind": fb_decision.check_kind,
                    },
                )
            self.emit_event(
                EventType.TOOL_RESULT,
                {
                    "tool_name": tool_name,
                    "returncode": processed_result.get("returncode", -1),
                    "output_chars": len(str(processed_result.get("output", ""))),
                    "exception_info": processed_result.get("exception_info", ""),
                },
            )
            outputs.append(processed_result)

        if self.config.enable_budget_advisory and outputs:
            advisory = self.budget_monitor.maybe_render_advisory(self.get_budget_snapshot())
            if advisory:
                tail = dict(outputs[-1])
                tail["output"] = f"{tail.get('output', '')}\n\n{advisory}".lstrip()
                outputs[-1] = tail

        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def _enforce_submission_guard(self, tool_name: str, *, allow_retry: bool = True) -> dict[str, Any] | None:
        """Validate SubmissionGuard identically across fresh execution and HITL approval resume.

        Returns an observation dict when the submission is rejected within retry allowance,
        returns None when allowed, or raises SubmissionGuardFailed on hard failure / retry exhaustion.
        """
        if not self.config.submission_guard.enabled:
            return None
        if self.submission_guard is None or self._submission_guard_config_error:
            err_msg = (
                self._submission_guard_config_error
                or "SubmissionGuard is enabled but guard instance is unavailable."
            )
            self.emit_event(
                EventType.TOOL_RESULT,
                {
                    "tool_name": tool_name,
                    "returncode": 1,
                    "submission_blocked": True,
                    "exhausted": True,
                    "issues": [err_msg],
                },
            )
            raise SubmissionGuardFailed([err_msg], reason="submission_guard_workspace_missing")
        try:
            verdict = self.submission_guard.validate()
        except Exception as guard_exc:
            err_msg = f"SubmissionGuard validator raised {type(guard_exc).__name__}: {guard_exc}"
            self.emit_event(
                EventType.TOOL_RESULT,
                {
                    "tool_name": tool_name,
                    "returncode": 1,
                    "submission_blocked": True,
                    "exhausted": True,
                    "issues": [err_msg],
                },
            )
            raise SubmissionGuardFailed([err_msg], reason="submission_guard_error") from guard_exc
        if not verdict.allowed:
            if allow_retry and self._submission_rejections < self.config.max_submission_retries:
                self._submission_rejections += 1
                self.emit_event(
                    EventType.TOOL_RESULT,
                    {
                        "tool_name": tool_name,
                        "returncode": 1,
                        "submission_blocked": True,
                        "issues": verdict.issues,
                    },
                )
                return {
                    "output": verdict.to_feedback_message(),
                    "returncode": 1,
                    "exception_info": "SubmissionGuardBlocked",
                }
            self.emit_event(
                EventType.TOOL_RESULT,
                {
                    "tool_name": tool_name,
                    "returncode": 1,
                    "submission_blocked": True,
                    "exhausted": True,
                    "issues": verdict.issues,
                },
            )
            raise SubmissionGuardFailed(verdict.issues, reason="submission_guard_exhausted")
        return None

    def _finalize_submission(self, exit_extra: dict[str, Any]) -> dict[str, Any]:
        """Unified finalization shared by normal execution and HITL approval resume.

        Enforces P0 #2.1 & #2.4 invariants:
          1. Run `pre_finalize_hook` (patch export, durable artifact upload, optional independent verification)
             STRICTLY BEFORE saving COMPLETED checkpoint or emitting TASK_FINISHED (which recycles sandbox).
          2. If deliverable export/upload/verification fails, emit TASK_FAILED (never TASK_FINISHED) and skip memory.
          3. Only record EpisodicMemoryStore when verification did not fail (`verified is not False`).
        """
        result = dict(exit_extra)
        deliverable_meta: dict[str, Any] = {}
        if self.pre_finalize_hook is not None:
            try:
                hook_res = dict(self.pre_finalize_hook(dict(result)) or {})
            except Exception as hook_exc:
                hook_res = {
                    "ok": False,
                    "exit_status": "DeliverableFailed",
                    "reason": "deliverable_hook_exception",
                    "error": f"{type(hook_exc).__name__}: {hook_exc}",
                    "verified": False,
                }
            if not hook_res.get("ok", False):
                fail_status = str(hook_res.get("exit_status") or "DeliverableFailed")
                fail_reason = str(hook_res.get("reason") or hook_res.get("error") or "deliverable_failed")
                fail_extra: dict[str, Any] = {
                    "exit_status": fail_status,
                    "submission": "",
                    "reason": fail_reason,
                    "error": str(hook_res.get("error") or fail_reason),
                    "verified": False,
                }
                for key in ("artifact_sha256", "base_commit", "repair_verdict", "verdict_reason"):
                    if hook_res.get(key) is not None:
                        fail_extra[key] = hook_res[key]
                self.save_checkpoint(status=TaskStatus.FAILED)
                failed_payload: dict[str, Any] = {
                    "exit_status": fail_status,
                    "reason": fail_reason,
                    "error": fail_extra["error"],
                    "verified": False,
                    "metrics": self.metrics.model_dump(mode="json"),
                }
                for key in ("artifact_sha256", "base_commit", "repair_verdict", "verdict_reason"):
                    if fail_extra.get(key) is not None:
                        failed_payload[key] = fail_extra[key]
                self.emit_event(EventType.TASK_FAILED, failed_payload)
                self.save(self.config.output_path)
                return fail_extra
            for key in ("artifact_sha256", "base_commit", "verified", "patch_empty", "repair_verdict", "verdict_reason"):
                if key in hook_res:
                    deliverable_meta[key] = hook_res[key]
                    result[key] = hook_res[key]

        self.save_checkpoint(status=TaskStatus.COMPLETED)
        verdict_str = str(deliverable_meta.get("repair_verdict") or "")
        memory_blocked_verdicts = {"NO_CHANGES", "VERIFICATION_FAILED", "ARTIFACT_FAILED", "SUBMITTED_UNVERIFIED"}
        should_record_memory = (
            self.config.enable_episodic_memory
            and self.memory_store is not None
            and deliverable_meta.get("verified", True) is not False
            and verdict_str.upper() not in memory_blocked_verdicts
        )
        if should_record_memory:
            verify_keywords = (
                "pytest", "mvn", "gradle", "javac", "unittest", "go test",
                "npm test", "pnpm test", "cargo test", "vitest", "jest",
                "make test", "verify_", "verify-", "check_",
            )
            seen_cmds: set[str] = set()
            verify_cmds: list[str] = []
            for cmd in self._executed_commands:
                clean_cmd = cmd.strip().splitlines()[0][:160]
                if clean_cmd not in seen_cmds and any(k in clean_cmd.lower() for k in verify_keywords):
                    seen_cmds.add(clean_cmd)
                    verify_cmds.append(clean_cmd)
            assert self.memory_store is not None
            self.memory_store.append(
                RepairLesson(
                    repo_name=self.config.memory_repo_name,
                    task_summary=self._current_task_text[:200] or self.task_id,
                    error_signatures=list(self.recent_error_signatures[-5:]),
                    fix_summary=str(result.get("submission", ""))[:240],
                    verify_commands=verify_cmds[-3:],
                    success=True,
                )
            )
        finished_payload: dict[str, Any] = {
            "exit_status": result.get("exit_status", "Submitted"),
            "submission_chars": len(str(result.get("submission", ""))),
            "metrics": self.metrics.model_dump(mode="json"),
        }
        finished_payload.update(deliverable_meta)
        self.emit_event(EventType.TASK_FINISHED, finished_payload)
        self.save(self.config.output_path)
        return result

    def _run_loop(self) -> dict:
        try:
            while True:
                if self.cancellation_checker is not None:
                    try:
                        cancelled = bool(self.cancellation_checker())
                    except Exception:
                        cancelled = False
                    if cancelled:
                        if self.checkpoint_store is not None:
                            self.save_checkpoint(status=TaskStatus.FAILED)
                        self.emit_event(
                            EventType.TASK_FAILED,
                            {
                                "exit_status": "Cancelled",
                                "reason": "cooperative_cancel",
                                "metrics": self.metrics.model_dump(mode="json"),
                            },
                        )
                        self.save(self.config.output_path)
                        return {"exit_status": "Cancelled", "submission": ""}
                try:
                    self.step()
                    self.n_consecutive_format_errors = 0
                    if self.config.checkpoint_every_step and self.checkpoint_store is not None:
                        self.save_checkpoint(status=TaskStatus.RUNNING)
                except ApprovalRequired as e:
                    self.save(self.config.output_path)
                    return dict(e.messages[-1].get("extra", {}))
                except SubmissionGuardFailed as e:
                    fail_extra = {
                        "exit_status": "SubmissionGuardFailed",
                        "submission": "",
                        "reason": e.reason,
                        "issues": e.issues,
                    }
                    self.add_messages(
                        {
                            "role": "exit",
                            "content": "; ".join(e.issues),
                            "extra": fail_extra,
                        }
                    )
                    self.save_checkpoint(status=TaskStatus.FAILED)
                    self.emit_event(
                        EventType.TASK_FAILED,
                        {
                            "exit_status": "SubmissionGuardFailed",
                            "reason": e.reason,
                            "issues": e.issues,
                            "metrics": self.metrics.model_dump(mode="json"),
                        },
                    )
                    self.save(self.config.output_path)
                    return fail_extra
                except FormatError as e:
                    self.cost += e.messages[0].get("extra", {}).get("cost", 0.0)
                    self.n_consecutive_format_errors += 1
                    if 0 < self.config.max_consecutive_format_errors <= self.n_consecutive_format_errors:
                        self.add_messages(
                            *e.messages,
                            {
                                "role": "exit",
                                "content": "RepeatedFormatError",
                                "extra": {"exit_status": "RepeatedFormatError", "submission": ""},
                            },
                        )
                    else:
                        self.add_messages(*e.messages)
                except InterruptAgentFlow as e:
                    self.add_messages(*e.messages)
                except Exception as e:
                    self.handle_uncaught_exception(e)
                    self.save_checkpoint(status=TaskStatus.FAILED)
                    self.emit_event(
                        EventType.TASK_FAILED,
                        {"exit_status": type(e).__name__, "error": str(e)},
                    )
                    raise
                finally:
                    self.save(self.config.output_path)

                if self.messages and self.messages[-1].get("role") == "exit":
                    exit_extra = self.messages[-1].get("extra", {})
                    exit_status = exit_extra.get("exit_status", "")
                    if exit_status == "Submitted":
                        return self._finalize_submission(exit_extra)
                    self.save_checkpoint(status=TaskStatus.FAILED)
                    self.emit_event(
                        EventType.TASK_FAILED,
                        {
                            "exit_status": exit_status,
                            "metrics": self.metrics.model_dump(mode="json"),
                        },
                    )
                    return dict(exit_extra)
        finally:
            self.event_sink.flush()

    def run(self, task: str = "", **kwargs: Any) -> dict:
        """Start a fresh run, optionally injecting a static RepoMap and Episodic Memory into the initial task prefix."""
        self._current_task_text = task
        self._executed_commands = []
        self._consecutive_bash_commands = []
        repo_map_text = ""
        if self.config.enable_repo_map and self.config.repo_root_for_map:
            repo_map_text = self.repo_map_generator.render(self.config.repo_root_for_map, query_text=task)

        episodic_memory_text = ""
        if self.config.enable_episodic_memory and self.memory_store is not None:
            recalled = self.memory_store.retrieve(
                task,
                repo_name=self.config.memory_repo_name,
                top_k=self.config.memory_top_k,
            )
            episodic_memory_text = self.memory_store.render_memory_block(recalled)

        mcp_catalog_text = ""
        if (
            self.config.enable_mcp_tool_search
            and self.tool_registry is not None
            and self.tool_registry.is_progressive_mode
        ):
            mcp_catalog_text = self.tool_registry.render_compact_catalog()

        self.extra_template_vars |= {
            "task": task,
            "repo_map": repo_map_text,
            "episodic_memory": episodic_memory_text,
            "mcp_tool_catalog": mcp_catalog_text,
            **kwargs,
        }
        self.messages = []
        user_content = self._render_template(self.config.instance_template)
        if repo_map_text and "<repo_map>" not in user_content:
            user_content = f"{user_content}\n\n{repo_map_text}"
        if episodic_memory_text and "<episodic_memory>" not in user_content:
            user_content = f"{user_content}\n\n{episodic_memory_text}"
        if mcp_catalog_text and "<mcp_tool_catalog>" not in user_content:
            user_content = f"{user_content}\n\n{mcp_catalog_text}"

        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=user_content),
        )
        self.emit_event(
            EventType.TASK_STARTED,
            {"task": task, "mode": "fresh", "repo_map_chars": len(repo_map_text)},
        )
        return self._run_loop()

    def resume_from_checkpoint(
        self,
        checkpoint_id: str,
        *,
        approval_decision: ApprovalDecision | None = None,
        min_seq_id: int | None = None,
        **kwargs: Any,
    ) -> dict:
        """Statelessly restore a CheckpointState on any worker and continue execution."""
        if self.checkpoint_store is None:
            raise ValueError("checkpoint_store must be configured to resume from checkpoint.")

        state = self.checkpoint_store.load(self.task_id, checkpoint_id)
        self.extra_template_vars |= kwargs
        self.messages = list(state.messages)
        self.n_calls = state.step_count
        self.cost = state.metrics.cost_usd
        self._seq_id = max(state.seq_id, min_seq_id or 0)
        self.latest_checkpoint_id = state.checkpoint_id
        if not self.base_commit and state.base_commit:
            self.base_commit = state.base_commit
        self.todo_items = list(state.todo_items)
        self.externalized_outputs = dict(state.externalized_outputs)
        self.recent_error_signatures = list(state.recent_error_signatures)
        self.doom_loop_detector.restore_error_signatures(self.recent_error_signatures)
        restore_ctx = getattr(self.context, "restore_state", None)
        if callable(restore_ctx) and state.context_state:
            restore_ctx(state.context_state)
        if isinstance(state.context_state, dict) and "budget_monitor" in state.context_state:
            self.budget_monitor.restore_state(state.context_state.get("budget_monitor"))
        if isinstance(state.context_state, dict) and "feedback_advisor" in state.context_state:
            self.feedback_advisor.restore_state(state.context_state.get("feedback_advisor"))
        if isinstance(state.context_state, dict) and "execution_plan" in state.context_state:
            self.plan_manager.restore_state(state.context_state.get("execution_plan"))
        self.metrics = state.metrics.model_copy(deep=True)

        self.emit_event(
            EventType.TASK_STARTED,
            {
                "mode": "resume",
                "checkpoint_id": checkpoint_id,
                "previous_status": state.status.value,
            },
        )

        if state.status == TaskStatus.WAITING_APPROVAL:
            pending = state.pending_approval
            if pending is None:
                raise ValueError(f"Checkpoint {checkpoint_id} is WAITING_APPROVAL but has no pending_approval.")
            if approval_decision is None:
                raise ValueError("approval_decision is required when resuming a WAITING_APPROVAL checkpoint.")
            if approval_decision.approval_id != pending.approval_id:
                raise ValueError(
                    f"Approval ID mismatch: expected '{pending.approval_id}', got '{approval_decision.approval_id}'."
                )
            if not self.messages:
                raise ValueError(f"Checkpoint {checkpoint_id} has empty message history.")

            last_assistant_msg = self.messages[-1]
            if approval_decision.approved:
                exec_action = dict(pending.raw_action)
                if approval_decision.modified_command:
                    exec_action["command"] = approval_decision.modified_command
                command = str(exec_action.get("command", ""))
                self.emit_event(
                    EventType.TOOL_CALL,
                    {
                        "tool_name": pending.tool_name,
                        "command": command,
                        "verdict": "APPROVED",
                        "approval_id": pending.approval_id,
                    },
                )
                try:
                    raw_output = self.env.execute(exec_action)
                except Submitted as e:
                    try:
                        blocked_obs = self._enforce_submission_guard(pending.tool_name, allow_retry=True)
                    except SubmissionGuardFailed as guard_fail:
                        fail_extra = {
                            "exit_status": "SubmissionGuardFailed",
                            "submission": "",
                            "reason": guard_fail.reason,
                            "issues": guard_fail.issues,
                        }
                        self.add_messages({"role": "exit", "content": "; ".join(guard_fail.issues), "extra": fail_extra})
                        self.save_checkpoint(status=TaskStatus.FAILED)
                        self.emit_event(
                            EventType.TASK_FAILED,
                            {
                                "exit_status": "SubmissionGuardFailed",
                                "reason": guard_fail.reason,
                                "issues": guard_fail.issues,
                                "metrics": self.metrics.model_dump(mode="json"),
                            },
                        )
                        self.save(self.config.output_path)
                        self.event_sink.flush()
                        return fail_extra
                    if blocked_obs is not None:
                        self.add_messages(
                            *self.model.format_observation_messages(last_assistant_msg, [blocked_obs], self.get_template_vars())
                        )
                        self.save_checkpoint(status=TaskStatus.RUNNING)
                        return self._run_loop()

                    self.emit_event(
                        EventType.TOOL_RESULT,
                        {"tool_name": pending.tool_name, "returncode": 0, "submitted": True},
                    )
                    self.add_messages(*e.messages)
                    exit_extra = dict(e.messages[-1].get("extra", {}))
                    try:
                        return self._finalize_submission(exit_extra)
                    finally:
                        self.event_sink.flush()

                output = self._post_process_tool_output(command, raw_output)
                self.emit_event(
                    EventType.TOOL_RESULT,
                    {
                        "tool_name": pending.tool_name,
                        "returncode": output.get("returncode", -1),
                        "output_chars": len(str(output.get("output", ""))),
                        "approved": True,
                    },
                )
            else:
                comment = approval_decision.comment or "No comment provided."
                output = {
                    "output": f"[APPROVAL REJECTED] Reviewer rejected command '{pending.command}'. Comment: {comment}",
                    "returncode": 126,
                    "exception_info": "ApprovalRejected",
                }
                self.emit_event(
                    EventType.TOOL_RESULT,
                    {
                        "tool_name": pending.tool_name,
                        "returncode": 126,
                        "approved": False,
                        "comment": comment,
                    },
                )

            self.add_messages(
                *self.model.format_observation_messages(last_assistant_msg, [output], self.get_template_vars())
            )
            self.save_checkpoint(status=TaskStatus.RUNNING)

        return self._run_loop()
