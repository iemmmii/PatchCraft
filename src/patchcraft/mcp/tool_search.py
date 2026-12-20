from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    spaced = _CAMEL_SPLIT_RE.sub(r"\1 \2", text).replace("_", " ").replace("-", " ").lower()
    return _TOKEN_RE.findall(spaced)


class McpToolDefinition(BaseModel):
    """MCP-compatible tool metadata with progressive-disclosure fields."""

    server_name: str = Field(min_length=1)
    name: str = Field(min_length=1)
    short_description: str = Field(min_length=1)
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    tags: list[str] = Field(default_factory=list)
    risk_level: Literal["read_only", "write", "high_risk"] = "read_only"
    always_loaded: bool = False

    @property
    def qualified_name(self) -> str:
        return f"{self.server_name}__{self.name}"

    def to_openai_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.qualified_name,
                "description": self.description or self.short_description,
                "parameters": self.input_schema,
            },
        }


class ToolSearchHit(BaseModel):
    qualified_name: str
    server_name: str
    name: str
    score: float
    risk_level: str
    short_description: str
    input_schema: dict[str, Any]


SEARCH_MCP_TOOLS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_mcp_tools",
        "description": (
            "Search the MCP tool catalog by capability keywords and load full parameter schemas "
            "for the top matching tools into the active session."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords describing needed tool capability"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                "server_name": {"type": "string", "description": "Optional MCP server filter"},
            },
            "required": ["query"],
        },
    },
}


class ToolSearchRegistry:
    """Progressive-disclosure MCP tool registry with BM25-style ranking and schema validation.

    Avoids prompt schema bloat when dozens of MCP tools are mounted across servers:
    - Below `disclosure_threshold`: exposes full schemas directly.
    - Above `disclosure_threshold`: exposes only `always_loaded` tools + `search_mcp_tools` + a compact
      one-line catalog, loading full schemas lazily on search hits.
    """

    def __init__(self, *, disclosure_threshold: int = 8) -> None:
        self.disclosure_threshold = disclosure_threshold
        self._tools: dict[str, McpToolDefinition] = {}
        self._executors: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._activated: set[str] = set()

    def register_tool(
        self,
        tool: McpToolDefinition,
        executor: Callable[[dict[str, Any]], Any] | None = None,
    ) -> str:
        qname = tool.qualified_name
        self._tools[qname] = tool
        if executor is not None:
            self._executors[qname] = executor
        if tool.always_loaded:
            self._activated.add(qname)
        return qname

    def register_mcp_server(
        self,
        server_name: str,
        raw_tools: list[dict[str, Any]],
        executor_factory: Callable[[str], Callable[[dict[str, Any]], Any]] | None = None,
    ) -> list[str]:
        """Bulk-register tools exported from an MCP server `tools/list` payload."""
        registered: list[str] = []
        for raw in raw_tools:
            name = raw["name"]
            full_desc = raw.get("description", "")
            short_desc = raw.get("short_description") or (full_desc.splitlines()[0][:120] if full_desc else name)
            tool = McpToolDefinition(
                server_name=server_name,
                name=name,
                short_description=short_desc,
                description=full_desc,
                input_schema=raw.get("inputSchema") or raw.get("input_schema") or {"type": "object", "properties": {}},
                tags=list(raw.get("tags", [])),
                risk_level=raw.get("risk_level", "read_only"),
                always_loaded=bool(raw.get("always_loaded", False)),
            )
            executor = executor_factory(name) if executor_factory else None
            registered.append(self.register_tool(tool, executor=executor))
        return registered

    @property
    def is_progressive_mode(self) -> bool:
        return len(self._tools) > self.disclosure_threshold

    def get_tool(self, qualified_name: str) -> McpToolDefinition | None:
        return self._tools.get(qualified_name)

    def render_compact_catalog(self) -> str:
        """Render a lightweight 1-line-per-tool directory for prompt prefix injection."""
        if not self._tools:
            return ""
        lines = ["<mcp_tool_catalog>"]
        for qname in sorted(self._tools):
            t = self._tools[qname]
            lines.append(f"- {qname} [{t.risk_level}]: {t.short_description}")
        lines.append("</mcp_tool_catalog>")
        return "\n".join(lines)

    def get_active_tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas currently active in this session."""
        if not self.is_progressive_mode:
            return [self._tools[k].to_openai_tool_schema() for k in sorted(self._tools)]

        schemas: list[dict[str, Any]] = [SEARCH_MCP_TOOLS_SCHEMA]
        for qname in sorted(self._activated):
            if qname in self._tools:
                schemas.append(self._tools[qname].to_openai_tool_schema())
        return schemas

    def estimate_schema_tokens_saved(self, *, chars_per_token: int = 4) -> dict[str, int]:
        """Quantify input token savings of progressive disclosure vs loading all tool schemas eagerly."""
        all_schemas = [self._tools[k].to_openai_tool_schema() for k in sorted(self._tools)]
        active_schemas = self.get_active_tool_schemas()
        catalog_chars = len(self.render_compact_catalog()) if self.is_progressive_mode else 0

        eager_tokens = len(json.dumps(all_schemas)) // chars_per_token
        progressive_tokens = (len(json.dumps(active_schemas)) + catalog_chars) // chars_per_token
        return {
            "eager_tokens": eager_tokens,
            "progressive_tokens": progressive_tokens,
            "tokens_saved": max(0, eager_tokens - progressive_tokens),
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        server_name: str | None = None,
        activate: bool = True,
    ) -> list[ToolSearchHit]:
        """BM25-style keyword search across tool names, tags, and descriptions; activates hits lazily."""
        query_tokens = _tokenize(query)
        candidates = [
            t for t in self._tools.values() if server_name is None or t.server_name == server_name
        ]
        if not candidates or not query_tokens:
            return []

        # Build weighted token bags per candidate tool
        doc_freqs: Counter[str] = Counter()
        doc_terms: dict[str, Counter[str]] = {}
        for tool in candidates:
            bag: Counter[str] = Counter()
            for tok in _tokenize(tool.name):
                bag[tok] += 4
            for tok in _tokenize(tool.server_name):
                bag[tok] += 2
            for tag in tool.tags:
                for tok in _tokenize(tag):
                    bag[tok] += 3
            for tok in _tokenize(tool.short_description):
                bag[tok] += 2
            for tok in _tokenize(tool.description):
                bag[tok] += 1
            doc_terms[tool.qualified_name] = bag
            for unique_tok in bag:
                doc_freqs[unique_tok] += 1

        n_docs = len(candidates)
        avg_len = sum(sum(c.values()) for c in doc_terms.values()) / max(1, n_docs)
        k1, b = 1.5, 0.75

        scored: list[tuple[float, McpToolDefinition]] = []
        for tool in candidates:
            bag = doc_terms[tool.qualified_name]
            doc_len = sum(bag.values()) or 1
            score = 0.0
            for qtok in query_tokens:
                tf = bag.get(qtok, 0)
                if tf == 0:
                    continue
                df = doc_freqs[qtok]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * doc_len / avg_len)))
            if score > 0.0:
                scored.append((score, tool))

        scored.sort(key=lambda item: (-item[0], item[1].qualified_name))
        hits: list[ToolSearchHit] = []
        for score, tool in scored[:top_k]:
            if activate:
                self._activated.add(tool.qualified_name)
            hits.append(
                ToolSearchHit(
                    qualified_name=tool.qualified_name,
                    server_name=tool.server_name,
                    name=tool.name,
                    score=round(score, 4),
                    risk_level=tool.risk_level,
                    short_description=tool.short_description,
                    input_schema=tool.input_schema,
                )
            )
        return hits

    def invoke(self, qualified_name: str, arguments: dict[str, Any]) -> Any:
        """Validate tool arguments against its JSON Schema and execute the registered handler."""
        tool = self._tools.get(qualified_name)
        if tool is None:
            raise KeyError(f"Unknown MCP tool: '{qualified_name}'")
        validator = Draft202012Validator(tool.input_schema)
        errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
        if errors:
            raise ValueError(f"Invalid arguments for '{qualified_name}': {errors[0].message}")
        executor = self._executors.get(qualified_name)
        if executor is None:
            raise RuntimeError(f"No executor bound for MCP tool '{qualified_name}'")
        return executor(arguments)


def parse_tool_search_command(command: str) -> str | None:
    """Detect virtual CLI search command `patchcraft-tool-search <query>`."""
    match = re.match(r"^\s*patchcraft-tool-search\s+(.+?)\s*$", command, re.DOTALL)
    if not match:
        return None
    raw = match.group(1).strip()
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        return raw[1:-1].strip()
    return raw


def parse_mcp_call_command(command: str) -> tuple[str, dict[str, Any]] | None:
    """Detect virtual CLI MCP call `patchcraft-mcp-call <qualified_name> [<json_args>]`."""
    match = re.match(r"^\s*patchcraft-mcp-call\s+([A-Za-z0-9_.-]+)(?:\s+(.*))?$", command, re.DOTALL)
    if not match:
        return None
    qualified_name = match.group(1).strip()
    raw_args = (match.group(2) or "").strip()
    if not raw_args:
        return qualified_name, {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        if len(raw_args) >= 2 and raw_args[0] == "'" and raw_args[-1] == "'":
            parsed = json.loads(raw_args[1:-1].replace("'\\''", "'"))
        elif len(raw_args) >= 2 and raw_args[0] == '"' and raw_args[-1] == '"':
            parsed = json.loads(raw_args[1:-1].replace('\\"', '"'))
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("MCP tool arguments must be a JSON object.")
    return qualified_name, parsed
