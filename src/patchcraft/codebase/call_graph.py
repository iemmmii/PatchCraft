from __future__ import annotations

import os
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.codebase.repo_map import DEFAULT_IGNORE_DIRS
from patchcraft.codebase.treesitter_extractor import _load_ts_language, _node_text

_EXT_TO_LANG = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
}

_BUILTIN_NOISE = frozenset(
    {
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "range",
        "enumerate",
        "zip",
        "isinstance",
        "issubclass",
        "hasattr",
        "getattr",
        "setattr",
        "super",
        "type",
        "min",
        "max",
        "sum",
        "any",
        "all",
        "sorted",
        "round",
        "abs",
        "open",
        "format",
        "append",
        "extend",
        "get",
        "items",
        "keys",
        "values",
        "strip",
        "split",
        "join",
        "replace",
        "startswith",
        "endswith",
        "lower",
        "upper",
        "toString",
        "equals",
        "hashCode",
        "valueOf",
        "println",
    }
)


class CallSite(BaseModel):
    caller_file: str
    caller_symbol: str
    caller_short: str
    caller_line: int
    callee_name: str
    call_line: int
    resolved_targets: list[str] = Field(default_factory=list)


class CallGraphHop(BaseModel):
    depth: int
    from_symbol: str
    to_symbol: str
    file_path: str
    line: int


class SymbolCallGraphReport(BaseModel):
    repo_root: str
    target_symbol: str
    direction: str = "both"
    max_depth: int = 2
    definitions: list[str] = Field(default_factory=list)
    direct_callers: list[CallSite] = Field(default_factory=list)
    direct_callees: list[CallSite] = Field(default_factory=list)
    upstream_hops: list[CallGraphHop] = Field(default_factory=list)
    downstream_hops: list[CallGraphHop] = Field(default_factory=list)
    impacted_files: list[str] = Field(default_factory=list)

    def format_text(self) -> str:
        lines = [
            f"[AST CALL GRAPH: {self.target_symbol}] (direction={self.direction}, depth={self.max_depth})",
            f"Definitions ({len(self.definitions)}): "
            + (", ".join(self.definitions) if self.definitions else "(none found)"),
            f"Impacted Files ({len(self.impacted_files)}): "
            + (", ".join(self.impacted_files) if self.impacted_files else "(none)"),
        ]
        if self.direction in ("both", "callers"):
            lines.append(f"\nUpstream Callers ({len(self.upstream_hops)} edge(s)):")
            if not self.upstream_hops:
                lines.append("  (none)")
            else:
                for h in self.upstream_hops:
                    lines.append(
                        f"  [hop {h.depth}] {h.from_symbol} -> {h.to_symbol} ({h.file_path}:{h.line})"
                    )
        if self.direction in ("both", "callees"):
            lines.append(f"\nDownstream Callees ({len(self.downstream_hops)} edge(s)):")
            if not self.downstream_hops:
                lines.append("  (none)")
            else:
                for h in self.downstream_hops:
                    lines.append(
                        f"  [hop {h.depth}] {h.from_symbol} -> {h.to_symbol} ({h.file_path}:{h.line})"
                    )
        return "\n".join(lines)

    def render_mermaid(self) -> str:
        edges: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for h in self.upstream_hops:
            pair = (h.from_symbol, h.to_symbol)
            if pair not in seen:
                seen.add(pair)
                edges.append(pair)
        for h in self.downstream_hops:
            pair = (h.from_symbol, h.to_symbol)
            if pair not in seen:
                seen.add(pair)
                edges.append(pair)

        nodes = sorted({a for a, _ in edges} | {b for _, b in edges} | {self.target_symbol})
        id_map = {n: f"F{idx}" for idx, n in enumerate(nodes)}
        lines = ["flowchart LR"]
        for n in nodes:
            safe = n.replace('"', "'")
            lines.append(f'    {id_map[n]}["{safe}"]')
        for src, dst in edges:
            lines.append(f"    {id_map[src]} --> {id_map[dst]}")
        return "\n".join(lines)


class _FunctionDefRecord:
    __slots__ = ("rel_path", "qual_name", "short_name", "start_line", "calls")

    def __init__(self, rel_path: str, qual_name: str, short_name: str, start_line: int) -> None:
        self.rel_path = rel_path
        self.qual_name = qual_name
        self.short_name = short_name
        self.start_line = start_line
        self.calls: list[tuple[str, int]] = []


class AstCallGraphAnalyzer:
    """Tree-sitter AST function/method-level call graph & multi-hop impact explorer.

    Extracts exact caller -> callee edges across Python, Java, TypeScript/TSX, and Go
    source files strictly from AST call expression nodes (ignoring comments and string literals)
    so SWE agents can inspect multi-hop upstream callers and downstream callees before refactoring.
    """

    def __init__(
        self,
        repo_root: Path | str,
        *,
        include_tests: bool = False,
        max_files: int = 400,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.include_tests = include_tests
        self.max_files = max(10, max_files)
        self._records: list[_FunctionDefRecord] = []
        self._by_short: dict[str, list[_FunctionDefRecord]] = defaultdict(list)
        self._by_qual: dict[str, list[_FunctionDefRecord]] = defaultdict(list)
        self._callsites_by_callee: dict[str, list[CallSite]] = defaultdict(list)
        self._callsites_by_caller_qual: dict[str, list[CallSite]] = defaultdict(list)
        self._indexed = False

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

    def build(self) -> None:
        if self._indexed:
            return
        self._indexed = True
        if not self.repo_root.is_dir():
            return

        file_count = 0
        for root_dir, dirs, files in os.walk(self.repo_root):
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS and not d.startswith("."))
            for fname in sorted(files):
                ext = Path(fname).suffix.lower()
                lang = _EXT_TO_LANG.get(ext)
                if not lang:
                    continue
                full = Path(root_dir) / fname
                rel = full.relative_to(self.repo_root).as_posix()
                if not self.include_tests and self._is_test_file(rel):
                    continue
                file_count += 1
                if file_count > self.max_files:
                    break
                try:
                    source = full.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                recs = self._extract_file_calls(rel, source, lang)
                for rec in recs:
                    self._records.append(rec)
                    self._by_short[rec.short_name].append(rec)
                    self._by_qual[rec.qual_name].append(rec)
            if file_count > self.max_files:
                break

        # Resolve call targets across indexed repository definitions
        for rec in self._records:
            for callee_name, call_line in rec.calls:
                if callee_name in _BUILTIN_NOISE and callee_name not in self._by_short:
                    continue
                targets = [
                    f"{t.rel_path}:{t.start_line} ({t.qual_name})"
                    for t in self._by_short.get(callee_name, ())
                ]
                site = CallSite(
                    caller_file=rec.rel_path,
                    caller_symbol=rec.qual_name,
                    caller_short=rec.short_name,
                    caller_line=rec.start_line,
                    callee_name=callee_name,
                    call_line=call_line,
                    resolved_targets=targets,
                )
                self._callsites_by_callee[callee_name].append(site)
                self._callsites_by_caller_qual[rec.qual_name].append(site)

    def _extract_file_calls(self, rel_path: str, source: str, lang: str) -> list[_FunctionDefRecord]:
        ts_lang = _load_ts_language(lang) if lang in ("python", "java", "typescript", "tsx") else None
        if ts_lang is not None:
            from tree_sitter import Parser

            parser = Parser(ts_lang)
            src_bytes = source.encode("utf-8")
            tree = parser.parse(src_bytes)
            out: list[_FunctionDefRecord] = []
            if lang == "python":
                self._cg_walk_python(tree.root_node, src_bytes, rel_path, None, None, out)
            elif lang == "java":
                self._cg_walk_java(tree.root_node, src_bytes, rel_path, None, None, out)
            elif lang in ("typescript", "tsx"):
                self._cg_walk_ts(tree.root_node, src_bytes, rel_path, None, None, out)
            return out
        return self._fallback_extract_calls(rel_path, source, lang)

    def _cg_walk_python(
        self,
        node: Any,
        src: bytes,
        rel_path: str,
        current_class: str | None,
        current_fn: _FunctionDefRecord | None,
        out: list[_FunctionDefRecord],
    ) -> None:
        ntype = node.type
        if ntype == "class_definition":
            name_node = node.child_by_field_name("name")
            cls_name = _node_text(src, name_node) if name_node is not None else current_class
            for child in node.children:
                self._cg_walk_python(child, src, rel_path, cls_name, current_fn, out)
            return

        if ntype == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                short = _node_text(src, name_node)
                qual = f"{current_class}.{short}" if current_class else short
                rec = _FunctionDefRecord(rel_path, qual, short, node.start_point[0] + 1)
                out.append(rec)
                body = node.child_by_field_name("body")
                if body is not None:
                    self._cg_walk_python(body, src, rel_path, current_class, rec, out)
                return

        if ntype == "call" and current_fn is not None:
            fn_node = node.child_by_field_name("function")
            callee = self._extract_py_callee(fn_node, src)
            if callee:
                current_fn.calls.append((callee, node.start_point[0] + 1))

        for child in node.children:
            self._cg_walk_python(child, src, rel_path, current_class, current_fn, out)

    @staticmethod
    def _extract_py_callee(fn_node: Any, src: bytes) -> str | None:
        if fn_node is None:
            return None
        if fn_node.type == "identifier":
            return _node_text(src, fn_node)
        if fn_node.type == "attribute":
            attr = fn_node.child_by_field_name("attribute")
            if attr is not None:
                return _node_text(src, attr)
        return None

    def _cg_walk_java(
        self,
        node: Any,
        src: bytes,
        rel_path: str,
        current_type: str | None,
        current_fn: _FunctionDefRecord | None,
        out: list[_FunctionDefRecord],
    ) -> None:
        ntype = node.type
        if ntype in {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}:
            name_node = node.child_by_field_name("name")
            cls_name = _node_text(src, name_node) if name_node is not None else current_type
            for child in node.children:
                self._cg_walk_java(child, src, rel_path, cls_name, current_fn, out)
            return

        if ntype in {"method_declaration", "constructor_declaration"}:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                short = _node_text(src, name_node)
                qual = f"{current_type}.{short}" if current_type else short
                rec = _FunctionDefRecord(rel_path, qual, short, node.start_point[0] + 1)
                out.append(rec)
                body = node.child_by_field_name("body")
                if body is not None:
                    self._cg_walk_java(body, src, rel_path, current_type, rec, out)
                return

        if ntype == "method_invocation" and current_fn is not None:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                current_fn.calls.append((_node_text(src, name_node), node.start_point[0] + 1))

        for child in node.children:
            self._cg_walk_java(child, src, rel_path, current_type, current_fn, out)

    def _cg_walk_ts(
        self,
        node: Any,
        src: bytes,
        rel_path: str,
        current_class: str | None,
        current_fn: _FunctionDefRecord | None,
        out: list[_FunctionDefRecord],
    ) -> None:
        ntype = node.type
        if ntype == "class_declaration":
            name_node = node.child_by_field_name("name")
            cls_name = _node_text(src, name_node) if name_node is not None else current_class
            for child in node.children:
                self._cg_walk_ts(child, src, rel_path, cls_name, current_fn, out)
            return

        if ntype in {"function_declaration", "method_definition"}:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                short = _node_text(src, name_node)
                qual = f"{current_class}.{short}" if current_class else short
                rec = _FunctionDefRecord(rel_path, qual, short, node.start_point[0] + 1)
                out.append(rec)
                body = node.child_by_field_name("body")
                if body is not None:
                    self._cg_walk_ts(body, src, rel_path, current_class, rec, out)
                return

        if ntype == "call_expression" and current_fn is not None:
            fn_node = node.child_by_field_name("function")
            if fn_node is not None:
                if fn_node.type == "identifier":
                    current_fn.calls.append((_node_text(src, fn_node), node.start_point[0] + 1))
                elif fn_node.type == "member_expression":
                    prop = fn_node.child_by_field_name("property")
                    if prop is not None:
                        current_fn.calls.append((_node_text(src, prop), node.start_point[0] + 1))

        for child in node.children:
            self._cg_walk_ts(child, src, rel_path, current_class, current_fn, out)

    @staticmethod
    def _fallback_extract_calls(rel_path: str, source: str, lang: str) -> list[_FunctionDefRecord]:
        # Clean regex fallback (primarily for Go or environments without tree-sitter grammars)
        def_re = re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(") if lang == "go" else re.compile(
            r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\("
        )
        call_re = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
        out: list[_FunctionDefRecord] = []
        current: _FunctionDefRecord | None = None
        for idx, raw_line in enumerate(source.splitlines(), start=1):
            stripped = re.sub(r'(["\'])(?:\\.|(?!\1).)*\1', "", raw_line)
            stripped = stripped.split("#", 1)[0].split("//", 1)[0]
            m = def_re.match(stripped)
            if m:
                current = _FunctionDefRecord(rel_path, m.group(1), m.group(1), idx)
                out.append(current)
                continue
            if current is not None:
                for cm in call_re.finditer(stripped):
                    cname = cm.group(1)
                    if cname not in {"if", "for", "while", "switch", "return", "func", "def"}:
                        current.calls.append((cname, idx))
        return out

    def analyze(
        self,
        symbol: str,
        *,
        direction: str = "both",
        max_depth: int = 2,
    ) -> SymbolCallGraphReport:
        self.build()
        clean_sym = symbol.strip()
        dir_norm = direction.strip().lower()
        if dir_norm not in ("both", "callers", "callees"):
            dir_norm = "both"
        depth_cap = max(1, min(5, int(max_depth)))

        short_target = clean_sym.rsplit(".", 1)[-1]
        matched_defs = self._by_qual.get(clean_sym) or self._by_short.get(short_target) or []
        def_labels = sorted({f"{r.rel_path}:{r.start_line} ({r.qual_name})" for r in matched_defs})
        impacted: set[str] = {r.rel_path for r in matched_defs}

        direct_callers: list[CallSite] = []
        upstream_hops: list[CallGraphHop] = []
        if dir_norm in ("both", "callers"):
            seen_nodes: set[str] = {short_target, clean_sym}
            seen_edges: set[tuple[str, str, str, int]] = set()
            q: deque[tuple[str, str, int]] = deque([(short_target, clean_sym, 1)])
            while q:
                callee_short, callee_label, hop = q.popleft()
                sites = self._callsites_by_callee.get(callee_short, ())
                for s in sites:
                    if s.caller_symbol == callee_label and s.caller_short == callee_short:
                        # Self-recursion edge: record once, do not re-enqueue
                        ekey = (s.caller_symbol, callee_label, s.caller_file, s.call_line)
                        if ekey not in seen_edges:
                            seen_edges.add(ekey)
                            if hop == 1:
                                direct_callers.append(s)
                            upstream_hops.append(
                                CallGraphHop(
                                    depth=hop,
                                    from_symbol=s.caller_symbol,
                                    to_symbol=callee_label,
                                    file_path=s.caller_file,
                                    line=s.call_line,
                                )
                            )
                            impacted.add(s.caller_file)
                        continue
                    ekey = (s.caller_symbol, callee_label, s.caller_file, s.call_line)
                    if ekey in seen_edges:
                        continue
                    seen_edges.add(ekey)
                    if hop == 1:
                        direct_callers.append(s)
                    upstream_hops.append(
                        CallGraphHop(
                            depth=hop,
                            from_symbol=s.caller_symbol,
                            to_symbol=callee_label,
                            file_path=s.caller_file,
                            line=s.call_line,
                        )
                    )
                    impacted.add(s.caller_file)
                    if hop < depth_cap and s.caller_symbol not in seen_nodes:
                        seen_nodes.add(s.caller_symbol)
                        q.append((s.caller_short, s.caller_symbol, hop + 1))

        direct_callees: list[CallSite] = []
        downstream_hops: list[CallGraphHop] = []
        if dir_norm in ("both", "callees"):
            seed_quals = [r.qual_name for r in matched_defs] or [clean_sym]
            seen_quals: set[str] = set(seed_quals)
            seen_down_edges: set[tuple[str, str, str, int]] = set()
            q_down: deque[tuple[str, int]] = deque((sq, 1) for sq in seed_quals)
            while q_down:
                caller_q, hop = q_down.popleft()
                for s in self._callsites_by_caller_qual.get(caller_q, ()):
                    resolved_recs = self._by_short.get(s.callee_name, ())
                    target_labels = [r.qual_name for r in resolved_recs] or [s.callee_name]
                    for tlabel in target_labels:
                        ekey = (caller_q, tlabel, s.caller_file, s.call_line)
                        if ekey in seen_down_edges:
                            continue
                        seen_down_edges.add(ekey)
                        if hop == 1:
                            direct_callees.append(s)
                        downstream_hops.append(
                            CallGraphHop(
                                depth=hop,
                                from_symbol=caller_q,
                                to_symbol=tlabel,
                                file_path=s.caller_file,
                                line=s.call_line,
                            )
                        )
                        impacted.add(s.caller_file)
                    for r in resolved_recs:
                        impacted.add(r.rel_path)
                        if hop < depth_cap and r.qual_name not in seen_quals:
                            seen_quals.add(r.qual_name)
                            q_down.append((r.qual_name, hop + 1))

        return SymbolCallGraphReport(
            repo_root=str(self.repo_root),
            target_symbol=clean_sym,
            direction=dir_norm,
            max_depth=depth_cap,
            definitions=def_labels,
            direct_callers=direct_callers,
            direct_callees=direct_callees,
            upstream_hops=upstream_hops,
            downstream_hops=downstream_hops,
            impacted_files=sorted(impacted),
        )
