from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.codebase.repo_map import (
    DEFAULT_IGNORE_DIRS,
    FileOutline,
    extract_go_outline,
    extract_java_outline,
    extract_python_outline,
)
from patchcraft.codebase.treesitter_extractor import extract_with_treesitter

_EXT_TO_LANG = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
}


class DependencyEdge(BaseModel):
    source: str
    target: str
    weight: int
    symbols: list[str] = Field(default_factory=list)


class FileDependencyNode(BaseModel):
    rel_path: str
    language: str
    defined_symbols: int = 0
    fan_in: int = 0
    fan_out: int = 0
    instability: float = 0.0


class DependencyGraphReport(BaseModel):
    repo_root: str
    total_files: int
    total_edges: int
    cycles: list[list[str]] = Field(default_factory=list)
    hotspots: list[FileDependencyNode] = Field(default_factory=list)
    edges: list[DependencyEdge] = Field(default_factory=list)

    def render_mermaid(self, max_nodes: int = 20) -> str:
        selected = {n.rel_path for n in self.hotspots[:max_nodes]}
        filtered_edges = [e for e in self.edges if e.source in selected and e.target in selected]
        nodes_in_graph = sorted(
            {e.source for e in filtered_edges} | {e.target for e in filtered_edges} | set(list(selected)[:max_nodes])
        )
        node_map = {n.rel_path: n for n in self.hotspots}
        id_map = {path: f"N{idx}" for idx, path in enumerate(nodes_in_graph)}

        lines = ["flowchart LR"]
        for path in nodes_in_graph:
            node = node_map.get(path)
            short = "/".join(path.split("/")[-2:]) if "/" in path else path
            label = f"{short} (in={node.fan_in}, out={node.fan_out})" if node else short
            safe_label = label.replace('"', "'")
            lines.append(f'    {id_map[path]}["{safe_label}"]')
        for edge in filtered_edges[: max_nodes * 3]:
            sym_hint = edge.symbols[0] if edge.symbols else str(edge.weight)
            safe_hint = sym_hint.replace('"', "'").replace("|", "/")
            lines.append(f"    {id_map[edge.source]} -->|{safe_hint}| {id_map[edge.target]}")
        return "\n".join(lines)

    def render_markdown(self, top_n: int = 12) -> str:
        lines = [
            "## PatchCraft AST Dependency & Hotspot Report",
            f"- **Source Files**: `{self.total_files}` | **Cross-File Edges**: `{self.total_edges}` | **Circular Cycles (SCC)**: `{len(self.cycles)}`",
            "",
            "### Top Architectural Hotspots (by Fan-In + Fan-Out)",
            "| File | Lang | Symbols | Fan-In | Fan-Out | Instability |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for node in self.hotspots[:top_n]:
            lines.append(
                f"| `{node.rel_path}` | `{node.language}` | `{node.defined_symbols}` | "
                f"`{node.fan_in}` | `{node.fan_out}` | `{node.instability:.2f}` |"
            )
        if self.cycles:
            lines.append("")
            lines.append("### Circular Dependency Cycles Detected")
            for idx, cyc in enumerate(self.cycles[:10], start=1):
                lines.append(f"{idx}. " + " -> ".join(f"`{p}`" for p in cyc))
        return "\n".join(lines)


class AstDependencyGraphAnalyzer:
    """Builds a Tree-sitter AST cross-file dependency graph, detects circular cycles via Tarjan SCC,
    and ranks architectural hotspots by afferent/efferent coupling."""

    def __init__(self, repo_root: Path | str, *, max_files: int = 400) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.max_files = max(10, max_files)

    @staticmethod
    def _extract_outline(rel_path: str, source: str, lang: str) -> FileOutline | None:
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
    def _is_test_file(rel_path: str) -> bool:
        low = rel_path.lower()
        name = low.rsplit("/", 1)[-1]
        return (
            "/tests/" in low
            or "/test/" in low
            or low.startswith(("tests/", "test/"))
            or name.startswith("test_")
            or name.endswith(("_test.py", "_test.go", "test.java"))
            or ".test." in name
            or ".spec." in name
        )

    @staticmethod
    def _tarjan_cycles(nodes: list[str], adj: dict[str, set[str]]) -> list[list[str]]:
        """Return all Strongly Connected Components with >= 2 nodes (true multi-file dependency cycles)."""
        index_counter = 0
        indices: dict[str, int] = {}
        lowlinks: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        cycles: list[list[str]] = []

        def strongconnect(v: str) -> None:
            nonlocal index_counter
            indices[v] = index_counter
            lowlinks[v] = index_counter
            index_counter += 1
            stack.append(v)
            on_stack.add(v)

            for w in sorted(adj.get(v, ())):
                if w not in indices:
                    strongconnect(w)
                    lowlinks[v] = min(lowlinks[v], lowlinks[w])
                elif w in on_stack:
                    lowlinks[v] = min(lowlinks[v], indices[w])

            if lowlinks[v] == indices[v]:
                scc: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc.append(w)
                    if w == v:
                        break
                if len(scc) >= 2:
                    cycles.append(sorted(scc))

        for n in sorted(nodes):
            if n not in indices:
                strongconnect(n)
        cycles.sort(key=lambda c: (-len(c), c[0]))
        return cycles

    def analyze(self, *, include_tests: bool = False) -> DependencyGraphReport:
        outlines: dict[str, FileOutline] = {}
        symbol_owners: dict[str, set[str]] = defaultdict(set)

        file_count = 0
        for root, dirs, filenames in os.walk(self.repo_root):
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS)
            for fname in sorted(filenames):
                p = Path(root) / fname
                lang = _EXT_TO_LANG.get(p.suffix.lower())
                if not lang:
                    continue
                rel = p.relative_to(self.repo_root).as_posix()
                if not include_tests and self._is_test_file(rel):
                    continue
                try:
                    if p.stat().st_size > 1024 * 1024:
                        continue
                    source = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                outline = self._extract_outline(rel, source, lang)
                if outline is None:
                    continue
                outlines[rel] = outline
                _GENERIC_NAMES = frozenset(
                    {
                        "main", "init", "test", "equals", "hashCode", "toString",
                        "save", "load", "parse", "render", "search", "close",
                        "reset", "check", "verify", "build", "create", "delete",
                        "update", "format", "validate", "execute", "handle",
                    }
                )
                for sym in outline.symbols:
                    # Index top-level types and module-level functions (not class methods like .save()/.parse())
                    if sym.parent is None and len(sym.name) >= 5 and sym.name not in _GENERIC_NAMES:
                        symbol_owners[sym.name].add(rel)
                file_count += 1
                if file_count >= self.max_files:
                    break
            if file_count >= self.max_files:
                break

        # Build directed edges: source file references a uniquely/narrowly defined symbol in target file
        edge_symbols: dict[tuple[str, str], list[str]] = defaultdict(list)
        adj: dict[str, set[str]] = defaultdict(set)
        in_deg: dict[str, int] = defaultdict(int)
        out_deg: dict[str, int] = defaultdict(int)

        for src, outline in outlines.items():
            for ref in sorted(outline.references):
                owners = symbol_owners.get(ref)
                # Ignore ubiquitous generic names defined in >3 files to keep graph crisp and accurate
                if not owners or len(owners) > 3:
                    continue
                for tgt in owners:
                    if tgt == src:
                        continue
                    syms = edge_symbols[(src, tgt)]
                    if ref not in syms:
                        syms.append(ref)

        edges: list[DependencyEdge] = []
        for (src, tgt), syms in sorted(edge_symbols.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            adj[src].add(tgt)
            out_deg[src] += 1
            in_deg[tgt] += 1
            edges.append(DependencyEdge(source=src, target=tgt, weight=len(syms), symbols=syms[:5]))

        nodes: list[FileDependencyNode] = []
        for rel, outline in outlines.items():
            fi = in_deg.get(rel, 0)
            fo = out_deg.get(rel, 0)
            instab = round(fo / (fi + fo), 3) if (fi + fo) > 0 else 0.0
            nodes.append(
                FileDependencyNode(
                    rel_path=rel,
                    language=outline.language,
                    defined_symbols=len(outline.symbols),
                    fan_in=fi,
                    fan_out=fo,
                    instability=instab,
                )
            )
        nodes.sort(key=lambda n: (-(n.fan_in + n.fan_out), -n.fan_in, n.rel_path))
        cycles = self._tarjan_cycles(list(outlines.keys()), adj)

        return DependencyGraphReport(
            repo_root=str(self.repo_root),
            total_files=len(outlines),
            total_edges=len(edges),
            cycles=cycles,
            hotspots=nodes,
            edges=edges,
        )
