from __future__ import annotations

import json
import sys
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.codebase import StaticDiagnosticsEngine


_MINI_LSP_SERVER_SCRIPT = """\
import json, sys

def send(obj):
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode("ascii") + body)
    sys.stdout.buffer.flush()

def recv():
    length = 0
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\\r\\n", b"\\n"):
            break
        s = line.decode("ascii", errors="ignore").strip().lower()
        if s.startswith("content-length:"):
            length = int(s.split(":", 1)[1].strip())
    if length <= 0:
        return None
    return json.loads(sys.stdin.buffer.read(length).decode("utf-8"))

while True:
    msg = recv()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}})
    elif method == "textDocument/didOpen":
        td = msg["params"]["textDocument"]
        diags = []
        for idx, line in enumerate(td["text"].splitlines()):
            if "UNDEFINED_LSP_TOKEN" in line:
                diags.append({
                    "range": {"start": {"line": idx, "character": 4}, "end": {"line": idx, "character": 20}},
                    "severity": 1,
                    "code": "reportUndefinedVariable",
                    "source": "mini-pyright-lsp",
                    "message": "UNDEFINED_LSP_TOKEN is not defined",
                })
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": td["uri"], "diagnostics": diags}})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif method == "exit":
        break
"""


def test_lsp_jsonrpc_client_and_python_java_semantic_diagnostics(tmp_path: Path) -> None:
    # 1. Zero-dep Python AST semantic diagnostics (F401 unused import, B006 mutable default, E722 bare except, F631 assert tuple, F601 dup key, W0101 unreachable)
    py_bad = tmp_path / "buggy.py"
    py_bad.write_text(
        "import os\n\n"
        "def add_item(x, buf=[]):\n"
        "    d = {'k': 1, 'k': 2}\n"
        "    assert (x > 0, 'bad')\n"
        "    try:\n"
        "        return buf + [x, UNDEFINED_LSP_TOKEN]\n"
        "        dead = 42\n"
        "    except:\n"
        "        return d\n",
        encoding="utf-8",
    )

    # 2. Live stdio LSP JSON-RPC 2.0 subprocess server communicating via Content-Length framing!
    lsp_script = tmp_path / "mini_lsp.py"
    lsp_script.write_text(_MINI_LSP_SERVER_SCRIPT, encoding="utf-8")

    engine = StaticDiagnosticsEngine(tmp_path, lsp_command=[sys.executable, str(lsp_script)])
    rep = engine.diagnose_file(py_bad)
    assert rep.clean is False
    assert "lsp-jsonrpc" in rep.backends_used
    codes = {d.code for d in rep.diagnostics}
    assert {"F401", "B006", "F601", "F631", "E722", "W0101", "reportUndefinedVariable"}.issubset(codes)

    # 3. Real JDK 17 javac -Xlint:all check on a Java file with compilation error (if javac present)
    java_bad = tmp_path / "Broken.java"
    java_bad.write_text("public class Broken { public int f() { return unknownVar; } }\n", encoding="utf-8")
    jrep = StaticDiagnosticsEngine(tmp_path).diagnose_file(java_bad)
    if "javac-xlint" in jrep.backends_used:
        assert jrep.clean is False and jrep.error_count >= 1

    # 4. Clean Python file passes CLI with exit code 0
    py_ok = tmp_path / "clean.py"
    py_ok.write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    cli_ok = CliRunner().invoke(app, ["lint", str(py_ok), "--workspace", str(tmp_path), "--json"])
    assert cli_ok.exit_code == 0
    assert json.loads(cli_ok.output)["clean"] is True
