from __future__ import annotations

import sys
from pathlib import Path

import pytest

from patchcraft.codebase import RepoMapConfig, RepoMapGenerator, extract_with_treesitter, is_treesitter_available
from patchcraft.mcp import McpProtocolError, StdioMcpClient, ToolSearchRegistry

MINI_MCP_SERVER_SCRIPT = """
import json
import sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    if req_id is None:
        continue  # notification
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "demo-mcp-server", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "query_jvm_heap",
                        "description": "Inspect JVM heap usage and GC pause stats for a service",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"service": {"type": "string"}},
                            "required": ["service"],
                        },
                    },
                    {
                        "name": "fail_intentionally",
                        "description": "Triggers an MCP tool error response",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        }
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "query_jvm_heap":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"service={args['service']} heap_used_mb=512"}],
                    "isError": False,
                },
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": "boom"}], "isError": True},
            }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


def test_treesitter_parses_complex_annotated_generic_java_and_typescript_and_go(tmp_path: Path) -> None:
    assert is_treesitter_available("java") is True
    assert is_treesitter_available("python") is True
    assert is_treesitter_available("typescript") is True

    java_src = """
package com.craft.order;

import com.craft.lock.DistributedLock;
import java.util.List;
import java.util.concurrent.CompletableFuture;

@Service
public class OrderSettlementService<T extends BaseOrder> {
    private final DistributedLock lock;

    @Transactional(rollbackFor = Exception.class)
    public CompletableFuture<List<T>> reconcileBatch(
            String tenantId,
            List<T> orders
    ) {
        return null;
    }

    public record SettlementSummary(String batchId, long netCents) {}
}
"""
    java_outline = extract_with_treesitter("OrderSettlementService.java", java_src, "java")
    assert java_outline is not None
    sym_names = {s.name for s in java_outline.symbols}
    assert "OrderSettlementService" in sym_names
    assert "reconcileBatch" in sym_names
    assert "SettlementSummary" in sym_names
    assert "DistributedLock" in java_outline.references

    # Build mixed 4-language repo (Java + Python + TypeScript + Go)
    (tmp_path / "OrderSettlementService.java").write_text(java_src, encoding="utf-8")
    (tmp_path / "client.ts").write_text(
        """
export interface TaskEvent {
  seqId: number;
  eventType: string;
}

export class TraceStreamClient {
  subscribe(taskId: string, lastSeqId: number): TaskEvent[] {
    return [];
  }
}
""",
        encoding="utf-8",
    )
    (tmp_path / "worker.go").write_text(
        """
package worker

type PoolConfig struct {
    MaxContainers int
}

func (p *PoolConfig) Validate(limit int) bool {
    return p.MaxContainers <= limit
}
""",
        encoding="utf-8",
    )
    (tmp_path / "helper.py").write_text("def compute_hash(x: str) -> str:\n    return x\n", encoding="utf-8")

    gen = RepoMapGenerator(RepoMapConfig(max_tokens=1500, min_files_for_map=1))
    rendered = gen.render(tmp_path, query_text="Inspect OrderSettlementService and TraceStreamClient")
    assert "OrderSettlementService" in rendered
    assert "reconcileBatch" in rendered
    assert "TraceStreamClient" in rendered
    assert "PoolConfig" in rendered
    assert "compute_hash" in rendered


def test_stdio_mcp_client_real_jsonrpc_handshake_discovery_and_invocation(tmp_path: Path) -> None:
    server_file = tmp_path / "mini_mcp_server.py"
    server_file.write_text(MINI_MCP_SERVER_SCRIPT, encoding="utf-8")

    registry = ToolSearchRegistry(disclosure_threshold=1)
    with StdioMcpClient([sys.executable, str(server_file)]) as client:
        assert client.server_info["name"] == "demo-mcp-server"
        registered = client.register_into(registry, server_name="jvm-ops")
        assert registered == ["jvm-ops__query_jvm_heap", "jvm-ops__fail_intentionally"]

        hits = registry.search("inspect jvm heap gc pause", top_k=1)
        assert len(hits) == 1
        assert hits[0].qualified_name == "jvm-ops__query_jvm_heap"

        result = registry.invoke("jvm-ops__query_jvm_heap", {"service": "order-svc"})
        assert result[0]["text"] == "service=order-svc heap_used_mb=512"

        with pytest.raises(McpProtocolError, match="returned error"):
            registry.invoke("jvm-ops__fail_intentionally", {})
