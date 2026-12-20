from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from patchcraft.codebase.repo_map import RepoMapConfig, RepoMapGenerator

_SUPPORTED_EXTS = {".py", ".java", ".ts", ".tsx", ".go"}
_IGNORED_DIRS = frozenset(
    {"target", "build", "dist", "node_modules", "__pycache__", ".git", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)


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


class CodebaseSearchIndex:
    """LSP-free multi-language symbol definition & reference navigator powered by Tree-sitter AST."""

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()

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

        for path in sorted(self.repo_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _SUPPORTED_EXTS:
                continue
            rel_parts = set(path.relative_to(self.repo_root).parts[:-1])
            if rel_parts & _IGNORED_DIRS or any(p.startswith(".patchcraft_") for p in rel_parts):
                continue
            rel = path.relative_to(self.repo_root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    hits.append(ReferenceHit(rel_path=rel, line=lineno, snippet=line.strip()[:160]))
                    if len(hits) >= limit:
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
