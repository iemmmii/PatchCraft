from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel, Field


class NativeToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_BUILTIN_TOOL_SPECS: tuple[NativeToolSpec, ...] = (
    NativeToolSpec(
        name="bash",
        description="Execute a shell command inside the isolated repository workspace/container.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1, "description": "Shell command to run."},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="outline_file",
        description="Return ONLY the compact Tree-sitter AST skeleton (imports, classes, methods, line spans) of a workspace file, saving 85%-95% tokens vs reading the whole file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "description": "Relative path of the source file inside the workspace."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="manage_plan",
        description="Create, update, inspect, or scope-drift-check a structured multi-file engineering execution plan persisted across checkpoints.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set", "update_step", "show", "check"]},
                "hypothesis": {"type": "string"},
                "target_files": {"type": "array", "items": {"type": "string", "minLength": 1}},
                "verification_command": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step_id": {"type": "string"},
                            "kind": {"type": "string", "enum": ["INVESTIGATE", "EDIT", "VERIFY", "REVIEW"]},
                            "title": {"type": "string", "minLength": 1},
                            "status": {"type": "string", "enum": ["PENDING", "IN_PROGRESS", "DONE", "SKIPPED"]},
                            "evidence": {"type": "string"},
                        },
                        "required": ["title"],
                        "additionalProperties": False,
                    },
                },
                "step_id": {"type": "string"},
                "status": {"type": "string", "enum": ["PENDING", "IN_PROGRESS", "DONE", "SKIPPED"]},
                "evidence": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="review_patch",
        description="Run AST-aware pre-submission semantic & security self-review on the current git diff, checking swallowed exceptions, test weakening, churn, and affected tests.",
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="read_symbol",
        description="Slice ONLY the exact Tree-sitter AST span of a Python/Java/TypeScript/Go class, method, or function.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Symbol name, Class.method, or rel/path.java::symbol.",
                },
                "max_matches": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="find_symbol",
        description="Find Tree-sitter AST symbol definitions matching a query across the repository.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="find_references",
        description="Find cross-file references to a symbol across the repository.",
        parameters={
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "minLength": 1},
            },
            "required": ["symbol"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="grep_code",
        description="AST-aware bounded text/regex search across workspace code and config files, returning matching lines with enclosing Tree-sitter AST symbols.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "minLength": 1, "maxLength": 256},
                "glob": {"type": "string"},
                "regex": {"type": "boolean"},
                "case_sensitive": {"type": "boolean"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="view_file",
        description="View a bounded line range of a file inside the workspace with line numbers.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="edit_file",
        description="Safely replace a unique exact snippet in a workspace file with backup rollback and syntax diagnostics.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "old_str": {"type": "string", "minLength": 1},
                "new_str": {"type": "string"},
            },
            "required": ["path", "old_str", "new_str"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="create_file",
        description="Safely create a new file inside the workspace with overwrite protection, backup rollback, and immediate syntax diagnostics.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="apply_batch_edits",
        description="Atomically apply coordinated edits across multiple files with pre-batch Git snapshot and Tree-sitter syntax rollback.",
        parameters={
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "minLength": 1},
                            "old_str": {"type": "string", "minLength": 1},
                            "new_str": {"type": "string"},
                        },
                        "required": ["path", "old_str", "new_str"],
                        "additionalProperties": False,
                    },
                },
                "fail_on_syntax_error": {"type": "boolean"},
            },
            "required": ["edits"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="rename_symbol",
        description="AST-precision multi-file symbol rename (Python/Java/TS/Go) targeting ONLY identifier AST nodes without corrupting comments, string literals, or substrings. Supports dry_run preview and atomic syntax rollback.",
        parameters={
            "type": "object",
            "properties": {
                "old_name": {"type": "string", "minLength": 1},
                "new_name": {"type": "string", "minLength": 1},
                "scope_glob": {"type": "string"},
                "dry_run": {"type": "boolean"},
            },
            "required": ["old_name", "new_name"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="call_graph",
        description="Trace multi-hop AST function/method callers and callees across repository files (Python/Java/TS/Go) to evaluate blast radius before refactoring.",
        parameters={
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "minLength": 1},
                "direction": {"type": "string", "enum": ["both", "callers", "callees"]},
                "depth": {"type": "integer", "minimum": 1, "maximum": 5},
                "include_tests": {"type": "boolean"},
            },
            "required": ["symbol"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="git_churn_risk",
        description="Rank historically churn-heavy and bug-fix-dense repository files combined with Tree-sitter AST symbol complexity.",
        parameters={
            "type": "object",
            "properties": {
                "days": {"type": "integer", "minimum": 1, "maximum": 3650},
                "top_n": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="check_breaking_changes",
        description="Audit working-tree edits against Git HEAD using AST signatures to catch removed public symbols or incompatible new required parameters.",
        parameters={
            "type": "object",
            "properties": {
                "base_ref": {"type": "string", "minLength": 1},
            },
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="code_complexity",
        description="Compute Tree-sitter AST McCabe cyclomatic complexity and max nesting depth for repository or modified files.",
        parameters={
            "type": "object",
            "properties": {
                "max_cc": {"type": "integer", "minimum": 1, "maximum": 100},
                "diff_only": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="check_patch_hygiene",
        description="Scan added (+) diff lines for leftover debug prints/breakpoints, merge conflict markers, Python tab indents, and trailing whitespace.",
        parameters={
            "type": "object",
            "properties": {
                "strict_warnings": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="static_diagnostics",
        description="Run syntax + semantic static analysis (Python AST semantic lint, javac -Xlint, Ruff, or LSP JSON-RPC 2.0) on a file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="apply_patch",
        description="Atomically apply a standard multi-file unified diff patch inside the workspace with pre-patch Git snapshot and Tree-sitter syntax rollback.",
        parameters={
            "type": "object",
            "properties": {
                "diff": {"type": "string", "minLength": 1},
                "fail_on_syntax_error": {"type": "boolean"},
            },
            "required": ["diff"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="select_affected_tests",
        description="Use the Tree-sitter AST dependency graph to select minimal tests impacted by modified files.",
        parameters={
            "type": "object",
            "properties": {
                "changed_files": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
            },
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="workspace_snapshot",
        description="Save, list, diff, or restore non-destructive pure-Git working-tree snapshots without modifying git history.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "list", "diff", "restore"]},
                "label": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="localize_error",
        description="Parse a saved compiler/test failure log into workspace-filtered AST failure locations.",
        parameters={
            "type": "object",
            "properties": {
                "log_path": {"type": "string", "minLength": 1},
            },
            "required": ["log_path"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="explore_subagent",
        description="Delegate read-only repository investigation to an isolated exploration subagent.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="search_mcp_tools",
        description="Search registered MCP tools via BM25 progressive disclosure and return full JSON schemas for top matches.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="invoke_mcp_tool",
        description="Invoke a discovered MCP server tool by qualified name with validated JSON arguments.",
        parameters={
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "minLength": 1},
                "arguments": {"type": "object"},
            },
            "required": ["tool_name", "arguments"],
            "additionalProperties": False,
        },
    ),
    NativeToolSpec(
        name="submit_patch",
        description="Run SubmissionGuard checks (anti-test-tampering, syntax, churn, security scan) and submit the final patch.",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
            },
            "additionalProperties": False,
        },
    ),
)


class NativeToolSchemaRegistry:
    """OpenAI/DeepSeek/Anthropic-compatible strict JSON Schema registry and dispatcher bridge.

    Validates structured function calls against Draft 2020-12 JSON Schema and translates them
    into canonical PatchCraft actions so PolicyGuard, HITL, EventSink, and SubmissionGuard
    enforce identical invariants across both shell-based and native function-calling models.
    """

    def __init__(self, specs: tuple[NativeToolSpec, ...] = _BUILTIN_TOOL_SPECS) -> None:
        self._specs: dict[str, NativeToolSpec] = {s.name: s for s in specs}
        self._validators: dict[str, Draft202012Validator] = {
            s.name: Draft202012Validator(s.parameters) for s in specs
        }

    def list_specs(self) -> list[NativeToolSpec]:
        return list(self._specs.values())

    def has_tool(self, name: str) -> bool:
        return name in self._specs

    def to_openai_tools(self, *, names: list[str] | None = None) -> list[dict[str, Any]]:
        selected = [self._specs[n] for n in names if n in self._specs] if names else self.list_specs()
        return [s.to_openai_tool() for s in selected]

    def validate_call(self, tool_name: str, arguments: dict[str, Any]) -> None:
        validator = self._validators.get(tool_name)
        if validator is None:
            raise KeyError(f"Unknown native tool: '{tool_name}'")
        try:
            validator.validate(arguments)
        except ValidationError as exc:
            path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
            raise ValueError(f"Invalid arguments for '{tool_name}' at {path}: {exc.message}") from exc

    def translate_to_action(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and translate a native function call into a canonical PatchCraft action dict."""
        self.validate_call(tool_name, arguments)
        if tool_name == "bash":
            return {"tool_name": "bash", "command": arguments["command"]}
        if tool_name == "outline_file":
            return {"tool_name": "bash", "command": f"patchcraft-outline {arguments['path']}"}
        if tool_name == "manage_plan":
            act = arguments["action"]
            if act in ("show", "check"):
                return {"tool_name": "bash", "command": f"patchcraft-plan {act}"}
            if act == "set":
                payload = json.dumps(
                    {
                        "hypothesis": arguments.get("hypothesis", ""),
                        "target_files": arguments.get("target_files", []),
                        "verification_command": arguments.get("verification_command", ""),
                        "steps": arguments.get("steps", []),
                    },
                    ensure_ascii=False,
                )
                return {"tool_name": "bash", "command": f"patchcraft-plan set {payload}"}
            if act == "update_step":
                if not arguments.get("step_id") or not arguments.get("status"):
                    raise ValueError("manage_plan action='update_step' requires 'step_id' and 'status'")
                payload = json.dumps(
                    {
                        "step_id": arguments["step_id"],
                        "status": arguments["status"],
                        "evidence": arguments.get("evidence", ""),
                    },
                    ensure_ascii=False,
                )
                return {"tool_name": "bash", "command": f"patchcraft-plan step {payload}"}
        if tool_name == "review_patch":
            return {"tool_name": "bash", "command": "patchcraft-review"}
        if tool_name == "read_symbol":
            out: dict[str, Any] = {"tool_name": "bash", "command": f"patchcraft-read-symbol {arguments['query']}"}
            if "max_matches" in arguments:
                out["max_matches"] = int(arguments["max_matches"])
            return out
        if tool_name == "find_symbol":
            return {"tool_name": "bash", "command": f"patchcraft-find-symbol {arguments['query']}"}
        if tool_name == "find_references":
            return {"tool_name": "bash", "command": f"patchcraft-find-refs {arguments['symbol']}"}
        if tool_name == "grep_code":
            return {
                "tool_name": "grep_code",
                "command": f"patchcraft-grep {arguments['pattern']}",
                "pattern": arguments["pattern"],
                "glob": arguments.get("glob", ""),
                "regex": bool(arguments.get("regex", False)),
                "case_sensitive": bool(arguments.get("case_sensitive", True)),
                "limit": int(arguments.get("limit", 30)),
            }
        if tool_name == "view_file":
            start = arguments.get("start_line", 1)
            end = arguments.get("end_line", start + 119)
            return {"tool_name": "bash", "command": f"patchcraft-view {arguments['path']} {start} {end}"}
        if tool_name == "edit_file":
            payload = json.dumps(
                {"path": arguments["path"], "old_str": arguments["old_str"], "new_str": arguments["new_str"]},
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-edit {payload}"}
        if tool_name == "create_file":
            payload = json.dumps(
                {
                    "path": arguments["path"],
                    "content": arguments["content"],
                    "overwrite": bool(arguments.get("overwrite", False)),
                },
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-create-file {payload}"}
        if tool_name == "apply_batch_edits":
            payload = json.dumps(
                {
                    "edits": arguments["edits"],
                    "fail_on_syntax_error": arguments.get("fail_on_syntax_error", True),
                },
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-apply-batch {payload}"}
        if tool_name == "rename_symbol":
            payload = json.dumps(
                {
                    "old_name": arguments["old_name"],
                    "new_name": arguments["new_name"],
                    "scope_glob": arguments.get("scope_glob", ""),
                    "dry_run": bool(arguments.get("dry_run", False)),
                },
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-rename-symbol {payload}"}
        if tool_name == "call_graph":
            payload = json.dumps(
                {
                    "symbol": arguments["symbol"],
                    "direction": arguments.get("direction", "both"),
                    "depth": int(arguments.get("depth", 2)),
                    "include_tests": bool(arguments.get("include_tests", False)),
                },
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-call-graph {payload}"}
        if tool_name == "git_churn_risk":
            payload = json.dumps(
                {
                    "days": int(arguments.get("days", 90)),
                    "top_n": int(arguments.get("top_n", 12)),
                },
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-churn-risk {payload}"}
        if tool_name == "check_breaking_changes":
            base_ref = str(arguments.get("base_ref", "HEAD")).strip() or "HEAD"
            return {"tool_name": "bash", "command": f"patchcraft-check-breaking {base_ref}"}
        if tool_name == "code_complexity":
            payload = json.dumps(
                {"max_cc": int(arguments.get("max_cc", 15)), "diff_only": bool(arguments.get("diff_only", True))},
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-complexity {payload}"}
        if tool_name == "check_patch_hygiene":
            flag = "--strict" if arguments.get("strict_warnings") else ""
            return {"tool_name": "bash", "command": f"patchcraft-hygiene {flag}".strip()}
        if tool_name == "static_diagnostics":
            return {"tool_name": "bash", "command": f"patchcraft-lint {arguments['path']}"}
        if tool_name == "apply_patch":
            payload = json.dumps(
                {
                    "diff": arguments["diff"],
                    "fail_on_syntax_error": arguments.get("fail_on_syntax_error", True),
                },
                ensure_ascii=False,
            )
            return {"tool_name": "bash", "command": f"patchcraft-apply-patch {payload}"}
        if tool_name == "select_affected_tests":
            files = arguments.get("changed_files") or []
            suffix = (" " + " ".join(files)) if files else ""
            return {"tool_name": "bash", "command": f"patchcraft-select-tests{suffix}"}
        if tool_name == "workspace_snapshot":
            act = arguments["action"]
            lbl = arguments.get("label", "").strip()
            if act in ("save", "diff", "restore") and not lbl:
                raise ValueError(f"workspace_snapshot action='{act}' requires a non-empty 'label'")
            cmd = f"patchcraft-snapshot {act}" + (f" {lbl}" if lbl else "")
            return {"tool_name": "bash", "command": cmd}
        if tool_name == "localize_error":
            return {"tool_name": "bash", "command": f"patchcraft-localize-error {arguments['log_path']}"}
        if tool_name == "explore_subagent":
            return {"tool_name": "explore_subagent", "query": arguments["query"], "command": ""}
        if tool_name == "search_mcp_tools":
            return {
                "tool_name": "search_mcp_tools",
                "query": arguments["query"],
                "top_k": arguments.get("top_k", 5),
                "command": "",
            }
        if tool_name == "invoke_mcp_tool":
            args_json = json.dumps(arguments["arguments"], ensure_ascii=False)
            return {"tool_name": "bash", "command": f"patchcraft-mcp-call {arguments['tool_name']} {args_json}"}
        if tool_name == "submit_patch":
            return {"tool_name": "bash", "command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}
        raise KeyError(f"Unhandled native tool: '{tool_name}'")
