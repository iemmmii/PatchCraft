from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DiagnosticIssue:
    file_path: str
    line: int
    message: str
    severity: str = "ERROR"


def check_python_syntax(file_path: Path | str) -> list[DiagnosticIssue]:
    """Fast stdlib syntax check for Python files (zero external LSP dependency)."""
    path = Path(file_path)
    if not path.is_file() or path.suffix.lower() != ".py":
        return []
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        ast.parse(source, filename=str(path))
        return []
    except SyntaxError as exc:
        return [
            DiagnosticIssue(
                file_path=str(path),
                line=exc.lineno or 1,
                message=exc.msg or str(exc),
                severity="ERROR",
            )
        ]


def check_treesitter_syntax(file_path: Path | str, lang_name: str, *, max_issues: int = 5) -> list[DiagnosticIssue] | None:
    """Zero-latency multi-language AST syntax check powered by tree-sitter ERROR / MISSING nodes.

    Returns None when the tree-sitter grammar for `lang_name` is unavailable so callers may fall back.
    """
    from patchcraft.codebase.treesitter_extractor import _load_ts_language

    lang = _load_ts_language(lang_name)
    if lang is None:
        return None

    path = Path(file_path)
    if not path.is_file():
        return []

    from tree_sitter import Parser

    src_bytes = path.read_bytes()
    parser = Parser(lang)
    tree = parser.parse(src_bytes)
    if not tree.root_node.has_error:
        return []

    issues: list[DiagnosticIssue] = []

    def _collect(node: Any) -> None:
        if len(issues) >= max_issues:
            return
        if node.is_missing:
            line = int(node.start_point[0]) + 1
            issues.append(
                DiagnosticIssue(
                    file_path=str(path),
                    line=line,
                    message=f"Missing expected {lang_name} token '{node.type}'",
                    severity="ERROR",
                )
            )
            return
        if node.type == "ERROR":
            line = int(node.start_point[0]) + 1
            snippet = src_bytes[node.start_byte : min(node.end_byte, node.start_byte + 60)].decode(
                "utf-8", errors="replace"
            )
            compact = " ".join(snippet.split())
            issues.append(
                DiagnosticIssue(
                    file_path=str(path),
                    line=line,
                    message=f"{lang_name.capitalize()} syntax error near '{compact or '<EOF>'}'",
                    severity="ERROR",
                )
            )
            return
        if node.has_error:
            for child in node.children:
                _collect(child)

    _collect(tree.root_node)
    return issues


def check_json_syntax(file_path: Path | str) -> list[DiagnosticIssue]:
    path = Path(file_path)
    if not path.is_file() or path.suffix.lower() != ".json":
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        json.loads(text)
        return []
    except json.JSONDecodeError as exc:
        return [DiagnosticIssue(file_path=str(path), line=exc.lineno, message=f"Invalid JSON: {exc.msg}")]


def check_yaml_syntax(file_path: Path | str) -> list[DiagnosticIssue]:
    path = Path(file_path)
    if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml"}:
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        yaml.safe_load(text)
        return []
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = (mark.line + 1) if mark is not None else 1
        problem = getattr(exc, "problem", None) or str(exc)
        return [DiagnosticIssue(file_path=str(path), line=line, message=f"Invalid YAML: {problem}")]


def check_syntax(file_path: Path | str) -> list[DiagnosticIssue]:
    """Unified zero-latency syntax diagnostic dispatcher for Python, Java, TypeScript/TSX, JSON, and YAML."""
    path = Path(file_path)
    if not path.is_file():
        return []
    suffix = path.suffix.lower()
    if suffix == ".py":
        return check_python_syntax(path)
    if suffix == ".java":
        ts_issues = check_treesitter_syntax(path, "java")
        return ts_issues if ts_issues is not None else []
    if suffix == ".ts":
        ts_issues = check_treesitter_syntax(path, "typescript")
        return ts_issues if ts_issues is not None else []
    if suffix == ".tsx":
        ts_issues = check_treesitter_syntax(path, "tsx")
        return ts_issues if ts_issues is not None else []
    if suffix == ".json":
        return check_json_syntax(path)
    if suffix in {".yaml", ".yml"}:
        return check_yaml_syntax(path)
    return []


def format_diagnostics(issues: list[DiagnosticIssue]) -> str:
    if not issues:
        return ""
    lines = ["[DIAGNOSTIC WARNINGS]"]
    for issue in issues:
        lines.append(f"- {issue.severity} {issue.file_path}:{issue.line}: {issue.message}")
    return "\n".join(lines)
