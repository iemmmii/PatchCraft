from __future__ import annotations

import ast
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.codebase.diagnostics import check_syntax

_LSP_SEVERITY_MAP = {1: "ERROR", 2: "WARNING", 3: "INFO", 4: "HINT"}
_EXT_TO_LSP_LANG = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "typescriptreact",
    ".go": "go",
}
_JAVAC_DIAG_RE = re.compile(r"^(.+?\.java):(\d+):\s*(error|warning|错误|警告):\s*(.+)$", re.IGNORECASE)


class SemanticDiagnostic(BaseModel):
    file_path: str
    line: int
    column: int = 1
    severity: str = "WARNING"
    code: str = ""
    source: str = "ast"
    message: str


class SemanticDiagnosticsReport(BaseModel):
    file_path: str
    backends_used: list[str] = Field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0
    clean: bool = True
    diagnostics: list[SemanticDiagnostic] = Field(default_factory=list)

    def format_text(self) -> str:
        verdict = "CLEAN" if self.clean else f"ISSUES (errors={self.error_count}, warnings={self.warning_count})"
        lines = [
            f"[STATIC / LSP DIAGNOSTICS: {verdict}] {self.file_path} (backends={','.join(self.backends_used) or 'none'})"
        ]
        for d in self.diagnostics[:25]:
            code_s = f" [{d.code}]" if d.code else ""
            lines.append(f"  - [{d.severity}] L{d.line}:{d.column}{code_s} ({d.source}) {d.message}")
        if not self.diagnostics:
            lines.append("  No syntax, lint, or LSP semantic diagnostics found.")
        return "\n".join(lines)


class LspDiagnosticsClient:
    """Authentic Language Server Protocol (LSP) JSON-RPC 2.0 client over stdio.

    Implements standard `Content-Length` framing (`initialize` -> `initialized` ->
    `textDocument/didOpen` -> `textDocument/publishDiagnostics` -> `shutdown`/`exit`)
    for pyright-langserver, ruff server, typescript-language-server, jdtls, or custom LSP servers.
    """

    def __init__(self, command: list[str], *, workspace_root: Path | str, timeout_sec: float = 8.0) -> None:
        self.command = list(command)
        self.workspace_root = Path(workspace_root).resolve()
        self.timeout_sec = max(1.0, float(timeout_sec))
        self._proc: subprocess.Popen[bytes] | None = None
        self._msg_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._next_id = 1

    def __enter__(self) -> LspDiagnosticsClient:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def start(self) -> None:
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=str(self.workspace_root),
        )
        reader = threading.Thread(target=self._reader_loop, daemon=True)
        reader.start()
        init_id = self._send_request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": self.workspace_root.as_uri(),
                "capabilities": {
                    "textDocument": {
                        "publishDiagnostics": {"relatedInformation": True},
                    }
                },
            },
        )
        self._wait_for_response(init_id)
        self._send_notification("initialized", {})

    def diagnose_file(self, file_path: Path | str) -> list[SemanticDiagnostic]:
        if self._proc is None:
            raise RuntimeError("LspDiagnosticsClient not started")
        fp = Path(file_path).resolve()
        uri = fp.as_uri()
        lang_id = _EXT_TO_LSP_LANG.get(fp.suffix.lower(), "plaintext")
        text = fp.read_text(encoding="utf-8", errors="replace")
        self._send_notification(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": lang_id,
                    "version": 1,
                    "text": text,
                }
            },
        )
        raw_diags: list[dict[str, Any]] = []
        deadline = self.timeout_sec
        while deadline > 0:
            try:
                msg = self._msg_queue.get(timeout=min(0.5, deadline))
            except queue.Empty:
                deadline -= 0.5
                continue
            if msg.get("method") == "textDocument/publishDiagnostics":
                params = msg.get("params") or {}
                if str(params.get("uri", "")).lower() == uri.lower():
                    raw_diags = list(params.get("diagnostics") or [])
                    break
        out: list[SemanticDiagnostic] = []
        for d in raw_diags:
            rng = (d.get("range") or {}).get("start") or {}
            sev_num = int(d.get("severity") or 1)
            out.append(
                SemanticDiagnostic(
                    file_path=str(fp),
                    line=int(rng.get("line", 0)) + 1,
                    column=int(rng.get("character", 0)) + 1,
                    severity=_LSP_SEVERITY_MAP.get(sev_num, "ERROR"),
                    code=str(d.get("code") or ""),
                    source=str(d.get("source") or "lsp"),
                    message=str(d.get("message") or "").strip(),
                )
            )
        return out

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._send_request("shutdown", None)
                self._send_notification("exit", None)
        except Exception:
            pass
        try:
            self._proc.wait(timeout=2)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None

    def _write_frame(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self._proc.stdin.write(header + body)
        self._proc.stdin.flush()

    def _send_request(self, method: str, params: Any) -> int:
        req_id = self._next_id
        self._next_id += 1
        self._write_frame({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        return req_id

    def _send_notification(self, method: str, params: Any) -> None:
        self._write_frame({"jsonrpc": "2.0", "method": method, "params": params})

    def _wait_for_response(self, req_id: int) -> dict[str, Any]:
        remaining = self.timeout_sec
        while remaining > 0:
            try:
                msg = self._msg_queue.get(timeout=min(0.5, remaining))
            except queue.Empty:
                remaining -= 0.5
                continue
            if msg.get("id") == req_id:
                return msg
        raise TimeoutError(f"LSP server timed out waiting for response id={req_id}")

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stream = self._proc.stdout
        while True:
            content_length = 0
            while True:
                line = stream.readline()
                if not line:
                    return
                if line in (b"\r\n", b"\n"):
                    break
                low = line.decode("ascii", errors="ignore").strip().lower()
                if low.startswith("content-length:"):
                    try:
                        content_length = int(low.split(":", 1)[1].strip())
                    except ValueError:
                        content_length = 0
            if content_length <= 0:
                continue
            raw_body = stream.read(content_length)
            if not raw_body:
                return
            try:
                self._msg_queue.put(json.loads(raw_body.decode("utf-8", errors="replace")))
            except json.JSONDecodeError:
                continue


class StaticDiagnosticsEngine:
    """Multi-backend static & semantic diagnostics combining AST syntax, zero-dep Python semantic
    linting, optional Ruff/LSP JSON-RPC 2.0 servers, and real JDK `javac -Xlint:all` checks."""

    def __init__(self, workspace_root: Path | str, *, lsp_command: list[str] | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.lsp_command = list(lsp_command) if lsp_command else None

    @staticmethod
    def _resolve_javac() -> str | None:
        for cand in (
            Path(os.environ.get("JAVA_HOME", "")) / "bin" / "javac.exe",
            Path(r"D:\Java\jdk-17\bin\javac.exe"),
        ):
            if cand.is_file():
                return str(cand)
        found = shutil.which("javac")
        if found and "javapath" not in found.lower():
            return found
        return found

    @staticmethod
    def lint_python_semantics(file_path: Path) -> list[SemanticDiagnostic]:
        source = file_path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=str(file_path))
        except SyntaxError:
            return []

        diags: list[SemanticDiagnostic] = []
        imported: dict[str, int] = {}
        loaded_names: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded_names.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                loaded_names.add(node.value.id)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if not bound.startswith("_"):
                        imported.setdefault(bound, node.lineno)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    if not bound.startswith("_"):
                        imported.setdefault(bound, node.lineno)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        diags.append(
                            SemanticDiagnostic(
                                file_path=str(file_path),
                                line=default.lineno,
                                severity="WARNING",
                                code="B006",
                                source="patchcraft-ast",
                                message=f"Mutable default argument in `{node.name}` (shared across calls; use `None`)",
                            )
                        )
            elif isinstance(node, ast.ExceptHandler) and node.type is None:
                diags.append(
                    SemanticDiagnostic(
                        file_path=str(file_path),
                        line=node.lineno,
                        severity="WARNING",
                        code="E722",
                        source="patchcraft-ast",
                        message="Bare `except:` catches SystemExit/KeyboardInterrupt; catch `Exception` explicitly",
                    )
                )
            elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Tuple) and len(node.test.elts) >= 2:
                diags.append(
                    SemanticDiagnostic(
                        file_path=str(file_path),
                        line=node.lineno,
                        severity="ERROR",
                        code="F631",
                        source="patchcraft-ast",
                        message="Assert on non-empty tuple is always True; remove parentheses around assert arguments",
                    )
                )
            elif isinstance(node, ast.Dict):
                seen_keys: set[object] = set()
                for k in node.keys:
                    if isinstance(k, ast.Constant):
                        if k.value in seen_keys:
                            diags.append(
                                SemanticDiagnostic(
                                    file_path=str(file_path),
                                    line=k.lineno,
                                    severity="WARNING",
                                    code="F601",
                                    source="patchcraft-ast",
                                    message=f"Duplicate dictionary literal key {k.value!r} silently overwrites earlier value",
                                )
                            )
                        seen_keys.add(k.value)

        # Also check simple string type annotations referencing imported names
        for name, lineno in sorted(imported.items(), key=lambda p: p[1]):
            if name not in loaded_names and f'"{name}"' not in source and f"'{name}'" not in source:
                diags.append(
                    SemanticDiagnostic(
                        file_path=str(file_path),
                        line=lineno,
                        severity="WARNING",
                        code="F401",
                        source="patchcraft-ast",
                        message=f"Imported symbol `{name}` appears unused",
                    )
                )

        # Unreachable statements immediately following return/raise in function bodies
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(body, list):
                for idx, stmt in enumerate(body[:-1]):
                    if isinstance(stmt, (ast.Return, ast.Raise)):
                        nxt = body[idx + 1]
                        diags.append(
                            SemanticDiagnostic(
                                file_path=str(file_path),
                                line=getattr(nxt, "lineno", stmt.lineno + 1),
                                severity="WARNING",
                                code="W0101",
                                source="patchcraft-ast",
                                message="Unreachable code detected after `return`/`raise`",
                            )
                        )
                        break

        return diags

    def _run_javac_lint(self, file_path: Path) -> list[SemanticDiagnostic] | None:
        javac = self._resolve_javac()
        if not javac:
            return None
        with tempfile.TemporaryDirectory(prefix="pc_javac_lint_") as out_dir:
            try:
                proc = subprocess.run(
                    [javac, "-J-Duser.language=en", "-Xlint:all", "-proc:none", "-d", out_dir, str(file_path)],
                    cwd=str(self.workspace_root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=8,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError):
                return None
        diags: list[SemanticDiagnostic] = []
        for raw in (proc.stderr or "").splitlines():
            m = _JAVAC_DIAG_RE.match(raw.strip())
            if m:
                sev_tok = m.group(3).lower()
                sev = "ERROR" if sev_tok in ("error", "错误") else "WARNING"
                diags.append(
                    SemanticDiagnostic(
                        file_path=str(file_path),
                        line=int(m.group(2)),
                        severity=sev,
                        code="JAVAC",
                        source="javac-xlint",
                        message=m.group(4).strip(),
                    )
                )
        return diags

    def _run_ruff(self, file_path: Path) -> list[SemanticDiagnostic] | None:
        ruff_bin = shutil.which("ruff")
        if not ruff_bin:
            return None
        proc = subprocess.run(
            [ruff_bin, "check", "--output-format", "json", str(file_path)],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        try:
            rows = json.loads(proc.stdout or "[]")
        except json.JSONDecodeError:
            return []
        out: list[SemanticDiagnostic] = []
        for r in rows if isinstance(rows, list) else []:
            loc = r.get("location") or {}
            out.append(
                SemanticDiagnostic(
                    file_path=str(file_path),
                    line=int(loc.get("row") or 1),
                    column=int(loc.get("column") or 1),
                    severity="ERROR" if str(r.get("code", "")).startswith("E9") else "WARNING",
                    code=str(r.get("code") or ""),
                    source="ruff",
                    message=str(r.get("message") or ""),
                )
            )
        return out

    def diagnose_file(self, file_path: Path | str) -> SemanticDiagnosticsReport:
        fp = Path(file_path).resolve()
        if not fp.is_file():
            return SemanticDiagnosticsReport(
                file_path=str(fp),
                error_count=1,
                clean=False,
                diagnostics=[
                    SemanticDiagnostic(
                        file_path=str(fp),
                        line=1,
                        severity="ERROR",
                        code="ENOENT",
                        source="patchcraft",
                        message=f"File not found: {file_path}",
                    )
                ],
            )

        backends: list[str] = ["syntax"]
        all_diags: list[SemanticDiagnostic] = []
        for syn in check_syntax(fp):
            all_diags.append(
                SemanticDiagnostic(
                    file_path=str(fp),
                    line=syn.line,
                    severity=syn.severity,
                    code="SYNTAX",
                    source="syntax",
                    message=syn.message,
                )
            )

        ext = fp.suffix.lower()
        if ext == ".py":
            backends.append("patchcraft-ast")
            all_diags.extend(self.lint_python_semantics(fp))
            ruff_res = self._run_ruff(fp)
            if ruff_res is not None:
                backends.append("ruff")
                all_diags.extend(ruff_res)
        elif ext == ".java" and self._resolve_javac():
            j_res = self._run_javac_lint(fp)
            if j_res is not None:
                backends.append("javac-xlint")
                all_diags.extend(j_res)

        if self.lsp_command:
            backends.append("lsp-jsonrpc")
            with LspDiagnosticsClient(self.lsp_command, workspace_root=self.workspace_root) as client:
                all_diags.extend(client.diagnose_file(fp))

        err_cnt = sum(1 for d in all_diags if d.severity == "ERROR")
        warn_cnt = sum(1 for d in all_diags if d.severity == "WARNING")
        return SemanticDiagnosticsReport(
            file_path=str(fp),
            backends_used=backends,
            error_count=err_cnt,
            warning_count=warn_cnt,
            clean=err_cnt == 0,
            diagnostics=all_diags,
        )
