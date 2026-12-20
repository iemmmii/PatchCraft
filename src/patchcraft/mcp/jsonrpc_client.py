from __future__ import annotations

import json
import subprocess
import threading
from typing import Any

import requests

from patchcraft.mcp.tool_search import ToolSearchRegistry

MCP_PROTOCOL_VERSION = "2024-11-05"


class McpProtocolError(RuntimeError):
    """Raised when an MCP server returns a JSON-RPC 2.0 error object or malformed payload."""


class StdioMcpClient:
    """Real JSON-RPC 2.0 MCP client communicating with external MCP servers over stdio pipes.

    Implements the standard MCP handshake (`initialize` -> `notifications/initialized`),
    `tools/list` discovery, and `tools/call` execution, binding directly into ToolSearchRegistry.
    """

    def __init__(self, command: list[str], *, cwd: str | None = None, env: dict[str, str] | None = None) -> None:
        self.command = list(command)
        self.cwd = cwd
        self.env = env
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self.server_info: dict[str, Any] = {}

    def connect(self) -> dict[str, Any]:
        if self._proc is not None:
            return self.server_info
        self._proc = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        init_res = self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "PatchCraft", "version": "0.1.0"},
            },
        )
        self.server_info = dict(init_res.get("serverInfo") or {})
        self._notify("notifications/initialized", {})
        return init_res

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        tools = result.get("tools", [])
        if not isinstance(tools, list):
            raise McpProtocolError(f"Expected list for tools/list result, got: {type(tools)}")
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise McpProtocolError(f"MCP tool '{name}' returned error: {result.get('content')}")
        return result.get("content", result)

    def register_into(self, registry: ToolSearchRegistry, *, server_name: str) -> list[str]:
        """Discover all tools from this MCP server and bind lazy JSON-RPC executors into ToolSearchRegistry."""
        if self._proc is None:
            self.connect()
        raw_tools = self.list_tools()
        return registry.register_mcp_server(
            server_name,
            raw_tools,
            executor_factory=lambda tool_name: (lambda args, tn=tool_name: self.call_tool(tn, args)),
        )

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        frame = {"jsonrpc": "2.0", "method": method, "params": params}
        with self._lock:
            self._proc.stdin.write(json.dumps(frame) + "\n")
            self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            frame = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            self._proc.stdin.write(json.dumps(frame) + "\n")
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if not line:
                    err_out = self._proc.stderr.read() if self._proc.stderr else ""
                    raise McpProtocolError(f"MCP server closed stdout unexpectedly during '{method}': {err_out[:500]}")
                stripped = line.strip()
                if not stripped:
                    continue
                resp = json.loads(stripped)
                if resp.get("id") != req_id:
                    continue  # skip asynchronous notifications
                if "error" in resp and resp["error"] is not None:
                    raise McpProtocolError(f"MCP error on '{method}': {resp['error']}")
                return dict(resp.get("result") or {})

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def __enter__(self) -> StdioMcpClient:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class HttpMcpClient:
    """JSON-RPC 2.0 over HTTP MCP client for remote MCP tool servers."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        auth_token: str | None = None,
        timeout_sec: int = 20,
        session: Any | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_sec = timeout_sec
        self._session = session or requests.Session()
        self._headers = {"Content-Type": "application/json"}
        if auth_token:
            self._headers["Authorization"] = f"Bearer {auth_token}"
        self._next_id = 0

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        body = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params}
        resp = self._session.post(self.endpoint_url, json=body, headers=self._headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        if "error" in data and data["error"] is not None:
            raise McpProtocolError(f"Remote MCP error on '{method}': {data['error']}")
        return dict(data.get("result") or {})

    def list_tools(self) -> list[dict[str, Any]]:
        return list(self._rpc("tools/list", {}).get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise McpProtocolError(f"Remote MCP tool '{name}' failed: {res.get('content')}")
        return res.get("content", res)

    def register_into(self, registry: ToolSearchRegistry, *, server_name: str) -> list[str]:
        raw_tools = self.list_tools()
        return registry.register_mcp_server(
            server_name,
            raw_tools,
            executor_factory=lambda tool_name: (lambda args, tn=tool_name: self.call_tool(tn, args)),
        )
