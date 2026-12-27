from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.codebase.repo_map import DEFAULT_IGNORE_DIRS, extract_go_outline, extract_java_outline, extract_python_outline
from patchcraft.codebase.treesitter_extractor import extract_with_treesitter

_EXT_TO_LANG = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
}


class FileOutlineSummary(BaseModel):
    rel_path: str
    language: str
    total_lines: int
    imports_summary: list[str] = Field(default_factory=list)
    symbols: list[dict[str, object]] = Field(default_factory=list)
    rendered_lines: int = 0
    reduction_pct: float = 0.0

    def format_text(self) -> str:
        header = (
            f"=== AST OUTLINE: {self.rel_path} [{self.language}] "
            f"({len(self.symbols)} symbols, {self.total_lines} lines, saved {self.reduction_pct:.1f}% vs full read) ==="
        )
        parts = [header]
        if self.imports_summary:
            parts.append("Imports/Package: " + " | ".join(self.imports_summary[:10]))
        if not self.symbols:
            parts.append("(no top-level classes/functions detected)")
        else:
            for sym in self.symbols:
                span = f"L{sym['start_line']}-L{sym['end_line']}" if sym.get("end_line") else f"L{sym['start_line']}"
                indent = "  " if sym.get("parent") else ""
                parts.append(f"{indent}{span} [{sym['kind']}] {sym['signature']}")
        return "\n".join(parts)


class SymbolSlice(BaseModel):
    rel_path: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    file_total_lines: int
    reduction_pct: float
    imports_summary: list[str] = Field(default_factory=list)
    numbered_code: str

    def format_text(self) -> str:
        header = (
            f"=== {self.rel_path}:{self.start_line}-{self.end_line} "
            f"[{self.kind} {self.qualified_name}] "
            f"({self.end_line - self.start_line + 1}/{self.file_total_lines} lines, saved {self.reduction_pct:.1f}%) ==="
        )
        parts = [header]
        if self.imports_summary:
            parts.append("Imports/Package: " + " | ".join(self.imports_summary[:8]))
        parts.append(self.numbered_code)
        return "\n".join(parts)


class SymbolContextReader:
    """Tree-sitter AST context slicer that reads ONLY the exact span of requested symbols.

    Supports queries in three natural forms:
      - `ClassName.methodName` (qualified match)
      - `symbolName` (bare function/method/class name)
      - `path/to/File.java::symbolName` (file-scoped disambiguation)
    """

    def __init__(self, workspace_root: Path | str, *, max_slice_lines: int = 160) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.max_slice_lines = max(20, max_slice_lines)

    def _iter_source_files(self) -> list[Path]:
        files: list[Path] = []
        for root, dirs, filenames in os.walk(self.workspace_root):
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS)
            for fname in sorted(filenames):
                p = Path(root) / fname
                if p.suffix.lower() in _EXT_TO_LANG:
                    files.append(p)
        return files

    @staticmethod
    def _extract_outline(rel_path: str, source: str, lang: str):
        if lang in ("python", "java", "typescript", "tsx"):
            ts = extract_with_treesitter(rel_path, source, lang)
            if ts is not None:
                return ts
        if lang == "python":
            return extract_python_outline(rel_path, source)
        if lang == "java":
            return extract_java_outline(rel_path, source)
        if lang == "go":
            return extract_go_outline(rel_path, source)
        return None

    @staticmethod
    def _extract_imports_summary(lines: list[str], lang: str) -> list[str]:
        imports: list[str] = []
        for line in lines[:80]:
            s = line.strip()
            if lang == "python" and (s.startswith("import ") or s.startswith("from ")):
                imports.append(s)
            elif lang == "java" and (s.startswith("package ") or s.startswith("import ")):
                imports.append(s.rstrip(";"))
            elif lang in ("typescript", "tsx") and s.startswith("import "):
                imports.append(s.rstrip(";"))
            elif lang == "go" and (s.startswith("package ") or s.startswith("import ")):
                imports.append(s)
            if len(imports) >= 10:
                break
        return imports

    @staticmethod
    def _expand_leading_doc_comment(lines: list[str], start_line: int, *, max_leading: int = 20) -> int:
        """Include immediately preceding JavaDoc/block comment or comment header above the symbol."""
        idx = start_line - 2  # 0-based line immediately above start_line
        if idx < 0:
            return start_line
        cur = start_line
        steps = 0
        while idx >= 0 and steps < max_leading:
            s = lines[idx].strip()
            if s.startswith(("@", "//", "#", "/*", "*", "*/")):
                cur = idx + 1
                idx -= 1
                steps += 1
                if s.startswith("/*"):
                    break
            else:
                break
        return cur

    def read_symbol(self, query: str, *, max_matches: int = 3) -> list[SymbolSlice]:
        raw = query.strip().strip("'\"")
        if not raw:
            return []

        file_filter: str | None = None
        sym_query = raw
        if "::" in raw:
            file_part, sym_query = raw.split("::", 1)
            file_filter = file_part.strip().replace("\\", "/")
            sym_query = sym_query.strip()

        if file_filter:
            target = (self.workspace_root / file_filter.lstrip("/\\")).resolve()
            try:
                target.relative_to(self.workspace_root)
            except ValueError as exc:
                raise ValueError(f"Refused path outside workspace: {file_filter}") from exc
            candidates = [target] if target.is_file() else []
        else:
            candidates = self._iter_source_files()

        matches: list[tuple[int, SymbolSlice]] = []
        low_query = sym_query.lower()

        for fpath in candidates:
            lang = _EXT_TO_LANG.get(fpath.suffix.lower())
            if not lang:
                continue
            rel = fpath.relative_to(self.workspace_root).as_posix()
            try:
                if fpath.stat().st_size > 2 * 1024 * 1024:
                    continue
                source = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            outline = self._extract_outline(rel, source, lang)
            if outline is None or not outline.symbols:
                continue

            lines = source.splitlines()
            total_lines = max(1, len(lines))
            imports_summary = self._extract_imports_summary(lines, lang)
            ordered_syms = sorted(outline.symbols, key=lambda s: s.line)

            for i, sym in enumerate(ordered_syms):
                qname = f"{sym.parent}.{sym.name}" if sym.parent else sym.name
                score: int | None = None
                if qname == sym_query:
                    score = 0
                elif sym.name == sym_query:
                    score = 1
                elif qname.lower() == low_query:
                    score = 2
                elif sym.name.lower() == low_query:
                    score = 3
                if score is None:
                    continue

                start = self._expand_leading_doc_comment(lines, sym.line)
                if sym.end_line is not None and sym.end_line >= sym.line:
                    end = sym.end_line
                else:
                    # Fallback for regex-only extractors (e.g., Go): read until next top-level symbol or +40 lines
                    next_line = ordered_syms[i + 1].line - 1 if i + 1 < len(ordered_syms) else total_lines
                    end = min(total_lines, max(sym.line, min(next_line, sym.line + 40)))

                truncated_note = ""
                if end - start + 1 > self.max_slice_lines:
                    end = start + self.max_slice_lines - 1
                    truncated_note = f"\n... [truncated at {self.max_slice_lines} lines; inspect further with patchcraft-view {rel} {end + 1} {end + 80}]"

                snippet_lines = [f"{ln:4d} | {lines[ln - 1]}" for ln in range(start, min(end, total_lines) + 1)]
                numbered_code = "\n".join(snippet_lines) + truncated_note
                slice_len = min(end, total_lines) - start + 1
                reduction = round(max(0.0, (1.0 - slice_len / total_lines) * 100.0), 1)
                matches.append(
                    (
                        score,
                        SymbolSlice(
                            rel_path=rel,
                            qualified_name=qname,
                            kind=sym.kind,
                            start_line=start,
                            end_line=min(end, total_lines),
                            file_total_lines=total_lines,
                            reduction_pct=reduction,
                            imports_summary=imports_summary,
                            numbered_code=numbered_code,
                        ),
                    )
                )

        matches.sort(key=lambda item: (item[0], item[1].end_line - item[1].start_line, item[1].rel_path))
        return [m[1] for m in matches[:max_matches]]

    def outline_file(self, rel_path: str) -> FileOutlineSummary:
        """Return a compact Tree-sitter AST skeleton of a single workspace file (85%-95% smaller than full file)."""
        clean = rel_path.strip().strip("'\"").replace("\\", "/")
        if not clean or clean.startswith("/") or ".." in Path(clean).parts:
            raise ValueError(f"Refused path outside workspace: {rel_path}")
        target = (self.workspace_root / clean).resolve()
        try:
            target.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError(f"Refused path outside workspace: {rel_path}") from exc
        if not target.is_file():
            raise FileNotFoundError(f"Workspace file not found: {rel_path}")

        lang = _EXT_TO_LANG.get(target.suffix.lower())
        if not lang:
            raise ValueError(f"Unsupported language for AST outline: '{target.suffix}' ({rel_path})")

        source = target.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()
        total_lines = max(1, len(lines))
        rel = target.relative_to(self.workspace_root).as_posix()
        imports = self._extract_imports_summary(lines, lang)
        outline = self._extract_outline(rel, source, lang)
        syms: list[dict[str, object]] = []
        if outline is not None:
            for sym in sorted(outline.symbols, key=lambda s: s.line):
                syms.append(
                    {
                        "name": sym.name,
                        "parent": sym.parent,
                        "kind": sym.kind,
                        "signature": sym.signature,
                        "start_line": sym.line,
                        "end_line": sym.end_line,
                    }
                )
        rendered_lines = 2 + (1 if imports else 0) + max(1, len(syms))
        reduction = round(max(0.0, (1.0 - rendered_lines / total_lines) * 100.0), 1)
        return FileOutlineSummary(
            rel_path=rel,
            language=lang,
            total_lines=total_lines,
            imports_summary=imports,
            symbols=syms,
            rendered_lines=rendered_lines,
            reduction_pct=reduction,
        )

    @staticmethod
    def format_slices(slices: list[SymbolSlice], query: str) -> str:
        if not slices:
            return f"[READ SYMBOL] No AST symbol matching '{query}' found in workspace."
        return "\n\n".join(s.format_text() for s in slices)
