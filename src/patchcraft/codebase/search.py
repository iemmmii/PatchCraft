from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path

from patchcraft.codebase.models import DEFAULT_IGNORE_DIRS
from patchcraft.codebase.repo_map import RepoMapConfig, RepoMapGenerator
from patchcraft.codebase.treesitter_extractor import extract_with_treesitter

_SUPPORTED_EXTS = {".py", ".java", ".ts", ".tsx", ".go"}
_GREP_TEXT_EXTS = {
    ".py", ".java", ".ts", ".tsx", ".js", ".jsx", ".go",
    ".yml", ".yaml", ".json", ".sql", ".xml", ".toml", ".md", ".html", ".sh", ".properties",
}
_AST_LANG_BY_EXT = {".py": "python", ".java": "java", ".ts": "typescript", ".tsx": "tsx"}
_IGNORED_DIRS = DEFAULT_IGNORE_DIRS


@dataclass(frozen=True)
class SymbolHit:
    rel_path: str
    line: int
    kind: str
    name: str
    signature: str


@dataclass(frozen=True)
class ReferenceHit:
    rel_path: str
    line: int
    snippet: str


@dataclass(frozen=True)
class GrepHit:
    rel_path: str
    line: int
    enclosing_symbol: str | None
    snippet: str


class CodebaseSearchIndex:
    """LSP-free multi-language symbol, reference & AST-aware grep navigator powered by Tree-sitter."""

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()

    def _iter_workspace_files(self, allowed_exts: set[str]) -> list[Path]:
        files: list[Path] = []
        for root, dirs, filenames in os.walk(self.repo_root):
            dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS and not d.startswith(".patchcraft_"))
            for fname in sorted(filenames):
                p = Path(root) / fname
                if p.suffix.lower() in allowed_exts:
                    files.append(p)
        return files

    @staticmethod
    def _build_symbol_spans(rel_path: str, source: str, ext: str) -> list[tuple[int, int, str]]:
        lang = _AST_LANG_BY_EXT.get(ext.lower())
        if not lang:
            return []
        outline = extract_with_treesitter(rel_path, source, lang)
        if outline is None or not outline.symbols:
            return []
        spans: list[tuple[int, int, str]] = []
        for sym in outline.symbols:
            label = f"{sym.parent}.{sym.name}" if sym.parent else sym.name
            end = sym.end_line if (sym.end_line is not None and sym.end_line >= sym.line) else sym.line
            spans.append((sym.line, end, label))
        return spans

    @staticmethod
    def _find_enclosing_symbol(spans: list[tuple[int, int, str]], lineno: int) -> str | None:
        # Prefer tightest enclosing span (e.g., Class.method over outer Class)
        best: tuple[int, str] | None = None
        for start, end, label in spans:
            if start <= lineno <= end:
                width = end - start
                if best is None or width < best[0]:
                    best = (width, label)
        return best[1] if best is not None else None

    def find_definitions(self, query: str, *, limit: int = 20) -> list[SymbolHit]:
        needle = query.strip().lower()
        if not needle:
            return []
        gen = RepoMapGenerator(RepoMapConfig(min_files_for_map=1))
        outlines = gen.scan_repository(self.repo_root)
        exact_hits: list[SymbolHit] = []
        partial_hits: list[SymbolHit] = []

        for outline in outlines:
            for sym in outline.symbols:
                name_l = sym.name.lower()
                sig_l = sym.signature.lower()
                hit = SymbolHit(
                    rel_path=outline.rel_path,
                    line=sym.line,
                    kind=sym.kind,
                    name=sym.name,
                    signature=sym.signature,
                )
                if name_l == needle:
                    exact_hits.append(hit)
                elif needle in name_l or needle in sig_l:
                    partial_hits.append(hit)

        return (exact_hits + partial_hits)[:limit]

    def find_references(self, symbol: str, *, limit: int = 30) -> list[ReferenceHit]:
        target = symbol.strip()
        if not target:
            return []
        pattern = re.compile(rf"\b{re.escape(target)}\b")
        hits: list[ReferenceHit] = []

        for path in self._iter_workspace_files(_SUPPORTED_EXTS):
            rel = path.relative_to(self.repo_root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    hits.append(ReferenceHit(rel_path=rel, line=lineno, snippet=line.strip()[:160]))
                    if len(hits) >= limit:
                        return hits
        return hits

    def grep(
        self,
        pattern: str,
        *,
        regex: bool = False,
        case_sensitive: bool = True,
        glob_pattern: str = "",
        limit: int = 30,
        max_file_bytes: int = 1_048_576,
    ) -> list[GrepHit]:
        raw = pattern.strip()
        if not raw:
            raise ValueError("Grep pattern must be non-empty.")
        if len(raw) > 256:
            raise ValueError("Grep pattern exceeds 256-character safety limit.")
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            compiled = re.compile(raw if regex else re.escape(raw), flags)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression '{raw}': {exc}") from exc

        bounded_limit = max(1, min(100, int(limit)))
        clean_glob = glob_pattern.strip().replace("\\", "/")
        hits: list[GrepHit] = []

        for path in self._iter_workspace_files(_GREP_TEXT_EXTS):
            rel = path.relative_to(self.repo_root).as_posix()
            if clean_glob and not (fnmatch.fnmatch(rel, clean_glob) or fnmatch.fnmatch(path.name, clean_glob)):
                continue
            try:
                if path.stat().st_size > max_file_bytes:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            matched_lines: list[tuple[int, str]] = []
            for lineno, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line[:2048]):
                    matched_lines.append((lineno, line.strip()[:160]))
                    if len(hits) + len(matched_lines) >= bounded_limit:
                        break
            if not matched_lines:
                continue

            # Lazily parse AST ONLY for files that actually matched to keep grep ultra-fast
            spans = self._build_symbol_spans(rel, text, path.suffix)
            for lineno, snippet in matched_lines:
                enclosing = self._find_enclosing_symbol(spans, lineno)
                hits.append(GrepHit(rel_path=rel, line=lineno, enclosing_symbol=enclosing, snippet=snippet))
                if len(hits) >= bounded_limit:
                    return hits
        return hits

    @staticmethod
    def format_definitions(hits: list[SymbolHit], query: str) -> str:
        if not hits:
            return f"[SYMBOL SEARCH] No definitions found matching '{query}'."
        lines = [f"[SYMBOL DEFINITIONS: {len(hits)} matches for '{query}']"]
        for h in hits:
            lines.append(f"- {h.rel_path}:{h.line} [{h.kind}] {h.signature}")
        return "\n".join(lines)

    @staticmethod
    def format_references(hits: list[ReferenceHit], symbol: str) -> str:
        if not hits:
            return f"[REFERENCE SEARCH] No references found for '{symbol}'."
        lines = [f"[SYMBOL REFERENCES: {len(hits)} matches for '{symbol}']"]
        for h in hits:
            lines.append(f"- {h.rel_path}:{h.line}: {h.snippet}")
        return "\n".join(lines)

    @staticmethod
    def format_grep_hits(hits: list[GrepHit], pattern: str) -> str:
        if not hits:
            return f"[GREP CODE] No matches found for '{pattern}'."
        lines = [f"[GREP CODE: {len(hits)} matches for '{pattern}']"]
        for h in hits:
            sym = f" [in {h.enclosing_symbol}]" if h.enclosing_symbol else ""
            lines.append(f"- {h.rel_path}:{h.line}{sym} | {h.snippet}")
        return "\n".join(lines)
