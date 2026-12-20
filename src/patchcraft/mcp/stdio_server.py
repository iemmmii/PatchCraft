from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from patchcraft.codebase.repo_map import RepoMapConfig, RepoMapGenerator
from patchcraft.mcp.jsonrpc_client import MCP_PROTOCOL_VERSION


class PatchCraftMcpServer:
    """Standalone JSON-RPC 2.0 MCP Server exposing PatchCraft's Tree-sitter codebase intelligence over stdio."""

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "repomap_query",
                "description": "Generate a Tree-sitter + PageRank structural <repo_map> ranked for a query.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Issue description or symbol name to boost"},
                        "max_tokens": {"type": "integer", "description": "Maximum token budget (default 1000)"},
                    },
                },
            },
            {
                "name": "find_symbol",
                "description": "Search Python, Java, TypeScript, and Go AST symbol definitions across the repository.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Case-insensitive symbol substring to search"},
                        "limit": {"type": "integer", "description": "Maximum matches to return (default 20)"},
                    },
                    "required": ["name"],
                },
            },
            {
                "name": "git_diff_summary",
                "description": "Return concise git status and diff statistics for the repository.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "repomap_query":
            query = str(arguments.get("query", ""))
            max_tokens = int(arguments.get("max_tokens", 1000))
            gen = RepoMapGenerator(RepoMapConfig(max_tokens=max_tokens, min_files_for_map=1))
            rendered = gen.render(self.repo_root, query_text=query)
            return {"content": [{"type": "text", "text": rendered or "No supported source files found."}], "isError": False}

        if name == "find_symbol":
            needle = str(arguments.get("name", "")).strip().lower()
            limit = int(arguments.get("limit", 20))
            if not needle:
                return {"content": [{"type": "text", "text": "Parameter 'name' is required."}], "isError": True}
            gen = RepoMapGenerator(RepoMapConfig(min_files_for_map=1))
            outlines = gen.scan_repository(self.repo_root)
            hits: list[str] = []
            for outline in outlines:
                for sym in outline.symbols:
                    if needle in sym.name.lower() or needle in sym.signature.lower():
                        hits.append(f"{outline.rel_path}:{sym.line} [{sym.kind}] {sym.signature}")
                        if len(hits) >= limit:
                            break
                if len(hits) >= limit:
                    break
            text = "\n".join(hits) if hits else f"No symbols matching '{needle}'."
            return {"content": [{"type": "text", "text": text}], "isError": False}

        if name == "git_diff_summary":
            status = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            stat = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            combined = f"STATUS:\n{status.stdout.strip() or '(clean)'}\n\nDIFF STAT:\n{stat.stdout.strip() or '(no unstaged diff)'}"
            return {"content": [{"type": "text", "text": combined}], "isError": False}

        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "patchcraft-codebase-mcp", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tool_definitions()}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = dict(params.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": req_id, "result": self.call_tool(tool_name, arguments)}

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run PatchCraft JSON-RPC 2.0 MCP Server over stdio.")
    parser.add_argument("--repo", default=".", help="Repository root directory")
    args = parser.parse_args(argv)
    PatchCraftMcpServer(args.repo).serve_stdio()


if __name__ == "__main__":
    main()
