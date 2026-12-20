from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.codebase.treesitter_extractor import extract_with_treesitter

# Noise path segments / packages belonging to stdlib, test runners, or third-party dependencies.
_NOISE_PATH_MARKERS = (
    "site-packages/",
    "dist-packages/",
    "node_modules/",
    "/_pytest/",
    "/pluggy/",
    "/unittest/",
    "/importlib/",
    "<frozen ",
    "\\site-packages\\",
    "\\node_modules\\",
    "\\_pytest\\",
)
_NOISE_JAVA_PREFIXES = (
    "java.",
    "javax.",
    "jdk.",
    "sun.",
    "org.junit.",
    "org.opentest4j.",
    "org.apache.maven.",
    "org.springframework.",
    "org.hibernate.",
    "com.sun.",
    "reactor.",
)

# Multi-language failure frame regexes (bounded linear scans, zero nested quantifiers)
_PY_TRACEBACK_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+)(?:,\s+in\s+([^\s]+))?')
_PY_PYTEST_LOC_RE = re.compile(
    r"^([A-Za-z0-9_./\\-]+\.py):(\d+):\s*(?:in\s+([A-Za-z_]\w*)|((?:[A-Za-z_]\w*(?:Error|Exception)|Failed).*))?$"
)
_JAVA_JAVAC_RE = re.compile(
    r"(?:\[ERROR\]\s+)?([A-Za-z0-9_.:/\\-]+\.java):(?:\[(\d+),(\d+)\]|(\d+):)\s*(?:error:\s*)?(.+)$"
)
_JAVA_STACK_RE = re.compile(
    r"^\s*at\s+(?:[A-Za-z0-9_.]+/)?([A-Za-z0-9_.$]+)\.([A-Za-z0-9_<>]+)\(([A-Za-z0-9_]+\.java):(\d+)\)"
)
_TS_TSC_RE = re.compile(
    r"^([A-Za-z0-9_.:/\\-]+\.tsx?)(?:\((\d+),(\d+)\)|:(\d+):(\d+))\s*[-:]\s*error\s+(TS\d+):\s*(.+)$"
)
_TS_STACK_RE = re.compile(
    r"^\s*at\s+(?:([A-Za-z0-9_.<>$]+)\s+\()?([A-Za-z0-9_.:/\\-]+\.[tj]sx?):(\d+)(?::(\d+))?\)?"
)
_GO_ERR_RE = re.compile(
    r"^\s*([A-Za-z0-9_./\\-]+\.go):(\d+)(?::(\d+))?:\s*(.+)$"
)
_ROOT_ERROR_RE = re.compile(
    r"^(?:E\s+)?(?:Caused by:\s*)?((?:[A-Za-z0-9_.$]*(?:Error|Exception|Failure|Panic|TS\d+))|Failed)(?::\s*(.*))?$"
)


class FailureFrame(BaseModel):
    language: str
    file_path: str
    line: int
    column: int | None = None
    symbol: str | None = None
    enclosing_ast_symbol: str | None = None
    error_type: str | None = None
    message: str = ""
    line_preview: str = ""
    in_workspace: bool = False
    is_test_file: bool = False


class FailureDiagnosticsReport(BaseModel):
    root_error: str | None = None
    total_raw_frames: int = 0
    noise_frames_filtered: int = 0
    frames: list[FailureFrame] = Field(default_factory=list)

    def format_compact(self, max_frames: int = 8) -> str:
        if not self.frames and not self.root_error:
            return ""
        lines: list[str] = ["--- STRUCTURED FAILURE LOCATIONS (workspace-filtered) ---"]
        if self.root_error:
            lines.append(f"Root Error: {self.root_error[:240]}")
        for idx, frame in enumerate(self.frames[:max_frames], start=1):
            sym = frame.enclosing_ast_symbol or frame.symbol
            sym_part = f" [in {sym}]" if sym else ""
            col_part = f":{frame.column}" if frame.column else ""
            msg_part = f" — {frame.message[:140]}" if frame.message else ""
            preview_part = f" | code: `{frame.line_preview[:100]}`" if frame.line_preview else ""
            lines.append(f"{idx}. {frame.file_path}:{frame.line}{col_part}{sym_part} ({frame.language}){msg_part}{preview_part}")
        if self.noise_frames_filtered > 0:
            lines.append(f"({self.noise_frames_filtered} runtime/dependency stack frame(s) filtered)")
        return "\n".join(lines)


class FailureDiagnosticsParser:
    """Deterministic multi-language parser mapping compiler/test failures to workspace files and AST symbols."""

    def __init__(self, workspace_root: Path | str | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve() if workspace_root is not None else None
        self._java_index: dict[str, list[Path]] | None = None
        self._ast_cache: dict[str, list[tuple[int, str]]] = {}

    @staticmethod
    def _is_noise_path(raw_path: str) -> bool:
        norm = raw_path.replace("\\", "/")
        return any(marker in norm or marker in raw_path for marker in _NOISE_PATH_MARKERS)

    @staticmethod
    def _is_test_path(rel_path: str) -> bool:
        low = rel_path.replace("\\", "/").lower()
        name = low.rsplit("/", 1)[-1]
        return (
            "/tests/" in low
            or "/test/" in low
            or low.startswith("tests/")
            or low.startswith("test/")
            or name.startswith("test_")
            or name.endswith("_test.py")
            or name.endswith("_test.go")
            or name.endswith("test.java")
            or ".test." in name
            or ".spec." in name
        )

    def _build_java_index(self) -> dict[str, list[Path]]:
        if self._java_index is not None:
            return self._java_index
        index: dict[str, list[Path]] = {}
        if self.workspace_root and self.workspace_root.is_dir():
            for p in self.workspace_root.rglob("*.java"):
                if any(part in {".git", "target", "build", "node_modules"} for part in p.parts):
                    continue
                index.setdefault(p.name, []).append(p)
        self._java_index = index
        return index

    def _resolve_workspace_file(self, raw_path: str, java_fqcn: str | None = None) -> tuple[str, Path | None, bool]:
        cleaned = raw_path.strip().replace("\\", "/")
        if self.workspace_root is None:
            return cleaned, None, False

        # 1. Direct relative or absolute path match inside workspace
        candidates: list[Path] = []
        p_raw = Path(raw_path.strip())
        if p_raw.is_absolute():
            candidates.append(p_raw)
        else:
            candidates.append(self.workspace_root / cleaned)

        for cand in candidates:
            try:
                resolved = cand.resolve()
                if resolved.is_file():
                    rel = resolved.relative_to(self.workspace_root).as_posix()
                    return rel, resolved, True
            except (ValueError, OSError):
                pass

        # 2. Java stack frame fallback: match package path + filename inside workspace
        if java_fqcn and cleaned.endswith(".java"):
            java_files = self._build_java_index().get(Path(cleaned).name, [])
            if java_files:
                pkg_suffix = java_fqcn.replace(".", "/")
                # Strip inner class suffix ($Foo)
                pkg_suffix = pkg_suffix.split("$", 1)[0] + ".java"
                for cand in java_files:
                    if cand.as_posix().endswith(pkg_suffix):
                        return cand.relative_to(self.workspace_root).as_posix(), cand, True
                # Single unique file by basename
                if len(java_files) == 1:
                    cand = java_files[0]
                    return cand.relative_to(self.workspace_root).as_posix(), cand, True

        # 3. Suffix match for paths produced inside container mount (e.g., /workspace/src/app.py)
        for prefix in ("/workspace/", "/app/", "/repo/"):
            if cleaned.startswith(prefix):
                sub = cleaned[len(prefix) :]
                cand = (self.workspace_root / sub).resolve()
                try:
                    if cand.is_file():
                        return cand.relative_to(self.workspace_root).as_posix(), cand, True
                except (ValueError, OSError):
                    pass

        return cleaned, None, False

    def _lookup_ast_symbol_and_preview(self, rel_path: str, abs_path: Path | None, line_no: int) -> tuple[str | None, str]:
        if abs_path is None or not abs_path.is_file() or line_no <= 0:
            return None, ""
        try:
            text = abs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, ""

        lines = text.splitlines()
        preview = lines[line_no - 1].strip() if 1 <= line_no <= len(lines) else ""

        if rel_path not in self._ast_cache:
            lang_map = {".py": "python", ".java": "java", ".ts": "typescript", ".tsx": "tsx"}
            lang = lang_map.get(abs_path.suffix.lower())
            symbols: list[tuple[int, str]] = []
            if lang:
                outline = extract_with_treesitter(rel_path, text, lang)
                if outline is not None:
                    for s in sorted(outline.symbols, key=lambda x: x.line):
                        label = f"{s.parent}.{s.name}" if s.parent else s.name
                        symbols.append((s.line, label))
            self._ast_cache[rel_path] = symbols

        enclosing: str | None = None
        for sym_line, sym_label in self._ast_cache[rel_path]:
            if sym_line <= line_no:
                enclosing = sym_label
            else:
                break
        return enclosing, preview

    def parse(self, log_text: str, *, max_frames: int = 12) -> FailureDiagnosticsReport:
        raw_frames: list[FailureFrame] = []
        root_error: str | None = None
        total_raw = 0
        filtered_noise = 0

        for raw_line in log_text.splitlines():
            line = raw_line[:4096]
            stripped = line.strip()
            if not stripped:
                continue

            # Capture most specific root error / Caused by line
            em = _ROOT_ERROR_RE.match(stripped)
            if em and ("Error" in em.group(1) or "Exception" in em.group(1) or "Failure" in em.group(1) or "Failed" == em.group(1) or "TS" in em.group(1)):
                candidate = stripped[2:].strip() if stripped.startswith("E ") else stripped
                if len(candidate) <= 300:
                    root_error = candidate

            # 1. Python standard traceback frame
            m = _PY_TRACEBACK_RE.search(line)
            if m:
                total_raw += 1
                raw_path, line_s, sym = m.group(1), m.group(2), m.group(3)
                if self._is_noise_path(raw_path):
                    filtered_noise += 1
                    continue
                rel, abs_p, in_ws = self._resolve_workspace_file(raw_path)
                ast_sym, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, int(line_s))
                raw_frames.append(
                    FailureFrame(
                        language="python",
                        file_path=rel,
                        line=int(line_s),
                        symbol=sym,
                        enclosing_ast_symbol=ast_sym,
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )
                continue

            # 2. pytest short frame (`src/a.py:42: AssertionError` or `tests/t.py:10: in test_foo`)
            m = _PY_PYTEST_LOC_RE.match(stripped)
            if m:
                total_raw += 1
                raw_path, line_s, sym, err_msg = m.group(1), m.group(2), m.group(3), m.group(4)
                if self._is_noise_path(raw_path):
                    filtered_noise += 1
                    continue
                rel, abs_p, in_ws = self._resolve_workspace_file(raw_path)
                ast_sym, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, int(line_s))
                if err_msg and not root_error:
                    root_error = err_msg.strip()
                raw_frames.append(
                    FailureFrame(
                        language="python",
                        file_path=rel,
                        line=int(line_s),
                        symbol=sym,
                        enclosing_ast_symbol=ast_sym,
                        message=(err_msg or "").strip(),
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )
                continue

            # 3. Java javac / Maven compile error
            m = _JAVA_JAVAC_RE.search(stripped)
            if m:
                total_raw += 1
                raw_path = m.group(1)
                line_no = int(m.group(2) or m.group(4))
                col_no = int(m.group(3)) if m.group(3) else None
                msg = m.group(5).strip()
                rel, abs_p, in_ws = self._resolve_workspace_file(raw_path)
                ast_sym, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, line_no)
                if not root_error:
                    root_error = f"javac: {msg}"
                raw_frames.append(
                    FailureFrame(
                        language="java",
                        file_path=rel,
                        line=line_no,
                        column=col_no,
                        enclosing_ast_symbol=ast_sym,
                        error_type="CompileError",
                        message=msg,
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )
                continue

            # 4. Java JVM stack frame (`at com.shop.OrderProcessor.cancel(OrderProcessor.java:88)`)
            m = _JAVA_STACK_RE.match(line)
            if m:
                total_raw += 1
                fqcn, method_name, java_file, line_s = m.group(1), m.group(2), m.group(3), m.group(4)
                if fqcn.startswith(_NOISE_JAVA_PREFIXES):
                    filtered_noise += 1
                    continue
                rel, abs_p, in_ws = self._resolve_workspace_file(java_file, java_fqcn=fqcn)
                ast_sym, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, int(line_s))
                raw_frames.append(
                    FailureFrame(
                        language="java",
                        file_path=rel,
                        line=int(line_s),
                        symbol=f"{fqcn.rsplit('.', 1)[-1]}.{method_name}",
                        enclosing_ast_symbol=ast_sym,
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )
                continue

            # 5. TypeScript tsc error
            m = _TS_TSC_RE.match(stripped)
            if m:
                total_raw += 1
                raw_path = m.group(1)
                line_no = int(m.group(2) or m.group(4))
                col_no = int(m.group(3) or m.group(5))
                ts_code, msg = m.group(6), m.group(7).strip()
                if self._is_noise_path(raw_path):
                    filtered_noise += 1
                    continue
                rel, abs_p, in_ws = self._resolve_workspace_file(raw_path)
                ast_sym, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, line_no)
                if not root_error:
                    root_error = f"{ts_code}: {msg}"
                raw_frames.append(
                    FailureFrame(
                        language="typescript",
                        file_path=rel,
                        line=line_no,
                        column=col_no,
                        enclosing_ast_symbol=ast_sym,
                        error_type=ts_code,
                        message=msg,
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )
                continue

            # 6. TypeScript/JS stack frame
            m = _TS_STACK_RE.match(line)
            if m:
                total_raw += 1
                sym, raw_path, line_s, col_s = m.group(1), m.group(2), m.group(3), m.group(4)
                if self._is_noise_path(raw_path):
                    filtered_noise += 1
                    continue
                rel, abs_p, in_ws = self._resolve_workspace_file(raw_path)
                ast_sym, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, int(line_s))
                raw_frames.append(
                    FailureFrame(
                        language="typescript" if rel.endswith((".ts", ".tsx")) else "javascript",
                        file_path=rel,
                        line=int(line_s),
                        column=int(col_s) if col_s else None,
                        symbol=sym,
                        enclosing_ast_symbol=ast_sym,
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )
                continue

            # 7. Go compiler / `go test` error
            m = _GO_ERR_RE.match(line)
            if m:
                total_raw += 1
                raw_path, line_s, col_s, msg = m.group(1), m.group(2), m.group(3), m.group(4).strip()
                if self._is_noise_path(raw_path):
                    filtered_noise += 1
                    continue
                rel, abs_p, in_ws = self._resolve_workspace_file(raw_path)
                _, preview = self._lookup_ast_symbol_and_preview(rel, abs_p, int(line_s))
                if not root_error:
                    root_error = msg
                raw_frames.append(
                    FailureFrame(
                        language="go",
                        file_path=rel,
                        line=int(line_s),
                        column=int(col_s) if col_s else None,
                        message=msg,
                        line_preview=preview,
                        in_workspace=in_ws,
                        is_test_file=self._is_test_path(rel),
                    )
                )

        # Deduplicate by (file_path, line) preserving richer metadata, then rank:
        # 1. in_workspace non-test source frames first
        # 2. in_workspace test frames second
        # 3. remaining external/unmapped frames
        dedup: dict[tuple[str, int], FailureFrame] = {}
        for f in raw_frames:
            key = (f.file_path, f.line)
            existing = dedup.get(key)
            if existing is None:
                dedup[key] = f
            else:
                if not existing.message and f.message:
                    existing.message = f.message
                if not existing.symbol and f.symbol:
                    existing.symbol = f.symbol
                if not existing.enclosing_ast_symbol and f.enclosing_ast_symbol:
                    existing.enclosing_ast_symbol = f.enclosing_ast_symbol

        ranked = sorted(
            dedup.values(),
            key=lambda f: (
                0 if (f.in_workspace and not f.is_test_file) else (1 if f.in_workspace else 2),
                0 if f.message else 1,
            ),
        )
        return FailureDiagnosticsReport(
            root_error=root_error,
            total_raw_frames=total_raw,
            noise_frames_filtered=filtered_noise,
            frames=ranked[:max_frames],
        )
