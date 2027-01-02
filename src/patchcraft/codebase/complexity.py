from __future__ import annotations

import os
import subprocess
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
}

_PY_BRANCH_NODES = frozenset(
    {
        "if_statement",
        "elif_clause",
        "for_statement",
        "while_statement",
        "except_clause",
        "with_statement",
        "conditional_expression",
        "boolean_operator",
        "case_clause",
    }
)
_PY_NEST_NODES = frozenset({"if_statement", "for_statement", "while_statement", "try_statement", "with_statement", "match_statement"})

_JAVA_BRANCH_NODES = frozenset(
    {
        "if_statement",
        "for_statement",
        "enhanced_for_statement",
        "while_statement",
        "do_statement",
        "catch_clause",
        "ternary_expression",
        "switch_block_statement_group",
        "switch_rule",
    }
)
_JAVA_NEST_NODES = frozenset({"if_statement", "for_statement", "enhanced_for_statement", "while_statement", "do_statement", "try_statement", "switch_expression"})

_TS_BRANCH_NODES = frozenset(
    {
        "if_statement",
        "for_statement",
        "for_in_statement",
        "while_statement",
        "do_statement",
        "catch_clause",
        "ternary_expression",
        "switch_case",
    }
)
_TS_NEST_NODES = frozenset({"if_statement", "for_statement", "for_in_statement", "while_statement", "do_statement", "try_statement", "switch_statement"})


class FunctionComplexity(BaseModel):
    rel_path: str
    language: str
    qual_name: str
    start_line: int
    end_line: int
    line_count: int
    cyclomatic: int
    max_nesting: int
    rating: str = "A"


class ComplexityReport(BaseModel):
    repo_root: str
    files_scanned: int = 0
    functions_scanned: int = 0
    max_cc_threshold: int = 15
    violations: list[FunctionComplexity] = Field(default_factory=list)
    top_complex: list[FunctionComplexity] = Field(default_factory=list)
    passed: bool = True

    def format_text(self, top_n: int = 12) -> str:
        verdict = "PASS" if self.passed else f"VIOLATIONS ({len(self.violations)})"
        lines = [
            f"[AST COMPLEXITY CHECK: {verdict}] (files={self.files_scanned}, functions={self.functions_scanned}, max_cc={self.max_cc_threshold})"
        ]
        for fn in self.top_complex[:top_n]:
            flag = " !" if fn.cyclomatic > self.max_cc_threshold else ""
            lines.append(
                f"  - [{fn.rating}]{flag} {fn.rel_path}:{fn.start_line} {fn.qual_name} | "
                f"CC={fn.cyclomatic} | depth={fn.max_nesting} | lines={fn.line_count}"
            )
        return "\n".join(lines)

    def render_markdown(self, top_n: int = 15) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"## PatchCraft AST Cyclomatic Complexity Report — **{verdict}**",
            (
                f"- **Files Scanned**: `{self.files_scanned}` | **Functions**: `{self.functions_scanned}` | "
                f"**Max CC Threshold**: `{self.max_cc_threshold}` | **Violations**: `{len(self.violations)}`"
            ),
            "",
            "| File | Symbol | Line | CC | Max Nesting | Lines | Grade |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for fn in self.top_complex[:top_n]:
            lines.append(
                f"| `{fn.rel_path}` | `{fn.qual_name}` | `{fn.start_line}` | `{fn.cyclomatic}` | "
                f"`{fn.max_nesting}` | `{fn.line_count}` | `{fn.rating}` |"
            )
        return "\n".join(lines)


def _cc_grade(cc: int) -> str:
    if cc <= 5:
        return "A"
    if cc <= 10:
        return "B"
    if cc <= 15:
        return "C"
    if cc <= 25:
        return "D"
    return "F"


class CodeComplexityAnalyzer:
    """Computes McCabe Cyclomatic Complexity, max nesting depth, and line span per function/method
    using Tree-sitter AST across Python, Java, and TypeScript/TSX files."""

    def __init__(self, repo_root: Path | str, *, max_files: int = 400) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.max_files = max(10, max_files)

    def analyze_source(self, rel_path: str, source: str, lang: str) -> list[FunctionComplexity]:
        ts_lang = _load_ts_language(lang)
        if ts_lang is None:
            return []
        from tree_sitter import Parser

        src = source.encode("utf-8")
        tree = Parser(ts_lang).parse(src)
        out: list[FunctionComplexity] = []
        if lang == "python":
            self._cc_walk_python(tree.root_node, src, rel_path, None, out)
        elif lang == "java":
            self._cc_walk_java(tree.root_node, src, rel_path, None, out)
        elif lang in ("typescript", "tsx"):
            self._cc_walk_ts(tree.root_node, src, rel_path, lang, None, out)
        return out

    def _measure_body(
        self,
        body: Any,
        src: bytes,
        branch_types: frozenset[str],
        nest_types: frozenset[str],
        binary_logical: bool,
    ) -> tuple[int, int]:
        cc = 1
        max_depth = 0

        def _rec(n: Any, depth: int) -> None:
            nonlocal cc, max_depth
            nt = n.type
            next_depth = depth
            if nt in branch_types:
                cc += 1
            elif binary_logical and nt == "binary_expression":
                txt = _node_text(src, n)
                # Count direct logical operator child tokens
                for ch in n.children:
                    if not ch.is_named and _node_text(src, ch) in ("&&", "||"):
                        cc += 1
            if nt in nest_types:
                next_depth = depth + 1
                if next_depth > max_depth:
                    max_depth = next_depth
            for ch in n.children:
                _rec(ch, next_depth)

        if body is not None:
            _rec(body, 0)
        return cc, max_depth

    def _cc_walk_python(
        self,
        node: Any,
        src: bytes,
        rel_path: str,
        current_class: str | None,
        out: list[FunctionComplexity],
    ) -> None:
        nt = node.type
        if nt == "class_definition":
            name_n = node.child_by_field_name("name")
            cls = _node_text(src, name_n) if name_n is not None else current_class
            for ch in node.children:
                self._cc_walk_python(ch, src, rel_path, cls, out)
            return
        if nt == "function_definition":
            name_n = node.child_by_field_name("name")
            if name_n is not None:
                short = _node_text(src, name_n)
                qual = f"{current_class}.{short}" if current_class else short
                s_line = node.start_point[0] + 1
                e_line = node.end_point[0] + 1
                body = node.child_by_field_name("body")
                cc, depth = self._measure_body(body, src, _PY_BRANCH_NODES, _PY_NEST_NODES, binary_logical=False)
                out.append(
                    FunctionComplexity(
                        rel_path=rel_path,
                        language="python",
                        qual_name=qual,
                        start_line=s_line,
                        end_line=e_line,
                        line_count=max(1, e_line - s_line + 1),
                        cyclomatic=cc,
                        max_nesting=depth,
                        rating=_cc_grade(cc),
                    )
                )
            return
        for ch in node.children:
            self._cc_walk_python(ch, src, rel_path, current_class, out)

    def _cc_walk_java(
        self,
        node: Any,
        src: bytes,
        rel_path: str,
        current_type: str | None,
        out: list[FunctionComplexity],
    ) -> None:
        nt = node.type
        if nt in {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}:
            name_n = node.child_by_field_name("name")
            cls = _node_text(src, name_n) if name_n is not None else current_type
            for ch in node.children:
                self._cc_walk_java(ch, src, rel_path, cls, out)
            return
        if nt in {"method_declaration", "constructor_declaration"}:
            name_n = node.child_by_field_name("name")
            if name_n is not None:
                short = _node_text(src, name_n)
                qual = f"{current_type}.{short}" if current_type else short
                s_line = node.start_point[0] + 1
                e_line = node.end_point[0] + 1
                body = node.child_by_field_name("body")
                cc, depth = self._measure_body(body, src, _JAVA_BRANCH_NODES, _JAVA_NEST_NODES, binary_logical=True)
                out.append(
                    FunctionComplexity(
                        rel_path=rel_path,
                        language="java",
                        qual_name=qual,
                        start_line=s_line,
                        end_line=e_line,
                        line_count=max(1, e_line - s_line + 1),
                        cyclomatic=cc,
                        max_nesting=depth,
                        rating=_cc_grade(cc),
                    )
                )
            return
        for ch in node.children:
            self._cc_walk_java(ch, src, rel_path, current_type, out)

    def _cc_walk_ts(
        self,
        node: Any,
        src: bytes,
        rel_path: str,
        lang: str,
        current_class: str | None,
        out: list[FunctionComplexity],
    ) -> None:
        nt = node.type
        if nt == "class_declaration":
            name_n = node.child_by_field_name("name")
            cls = _node_text(src, name_n) if name_n is not None else current_class
            for ch in node.children:
                self._cc_walk_ts(ch, src, rel_path, lang, cls, out)
            return
        if nt in {"function_declaration", "method_definition"}:
            name_n = node.child_by_field_name("name")
            if name_n is not None:
                short = _node_text(src, name_n)
                qual = f"{current_class}.{short}" if current_class else short
                s_line = node.start_point[0] + 1
                e_line = node.end_point[0] + 1
                body = node.child_by_field_name("body")
                cc, depth = self._measure_body(body, src, _TS_BRANCH_NODES, _TS_NEST_NODES, binary_logical=True)
                out.append(
                    FunctionComplexity(
                        rel_path=rel_path,
                        language=lang,
                        qual_name=qual,
                        start_line=s_line,
                        end_line=e_line,
                        line_count=max(1, e_line - s_line + 1),
                        cyclomatic=cc,
                        max_nesting=depth,
                        rating=_cc_grade(cc),
                    )
                )
            return
        for ch in node.children:
            self._cc_walk_ts(ch, src, rel_path, lang, current_class, out)

    def analyze_repo(
        self,
        *,
        max_cc: int = 15,
        diff_only: bool = False,
        base_ref: str = "HEAD",
        top_n: int = 20,
    ) -> ComplexityReport:
        candidates: list[Path] = []
        if diff_only and (self.repo_root / ".git").exists():
            proc = subprocess.run(
                ["git", "diff", "--name-only", base_ref],
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode == 0:
                for raw in sorted(set(l.strip() for l in proc.stdout.splitlines() if l.strip())):
                    fp = self.repo_root / raw
                    if fp.is_file() and fp.suffix.lower() in _EXT_TO_LANG:
                        candidates.append(fp)
        else:
            for rdir, dirs, files in os.walk(self.repo_root):
                dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS and not d.startswith("."))
                for fname in sorted(files):
                    fp = Path(rdir) / fname
                    if fp.suffix.lower() in _EXT_TO_LANG:
                        candidates.append(fp)
                        if len(candidates) >= self.max_files:
                            break
                if len(candidates) >= self.max_files:
                    break

        all_fns: list[FunctionComplexity] = []
        scanned_files = 0
        for fp in candidates:
            lang = _EXT_TO_LANG.get(fp.suffix.lower())
            if not lang:
                continue
            rel = fp.relative_to(self.repo_root).as_posix()
            try:
                src = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            scanned_files += 1
            all_fns.extend(self.analyze_source(rel, src, lang))

        all_fns.sort(key=lambda f: (-f.cyclomatic, -f.max_nesting, -f.line_count, f.rel_path))
        cap_cc = max(1, int(max_cc))
        violations = [f for f in all_fns if f.cyclomatic > cap_cc]
        return ComplexityReport(
            repo_root=str(self.repo_root),
            files_scanned=scanned_files,
            functions_scanned=len(all_fns),
            max_cc_threshold=cap_cc,
            violations=violations,
            top_complex=all_fns[: max(1, int(top_n))],
            passed=len(violations) == 0,
        )
