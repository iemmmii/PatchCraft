from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "target",
        "build",
        "dist",
        ".idea",
        ".vscode",
        ".gradle",
    }
)

_JAVA_TYPE_RE = re.compile(
    r"^\s*(?:public|protected|private)?\s*(?:static\s+)?(?:final\s+|abstract\s+|sealed\s+)?\b"
    r"(class|interface|enum|record)\s+([A-Za-z_]\w*)"
)
_JAVA_METHOD_RE = re.compile(
    r"^\s*(?:public|protected|private)\s+(?:static\s+)?(?:final\s+|synchronized\s+|abstract\s+|default\s+)*"
    r"(?:<[^>]+>\s+)?([\w.<>\[\], ?]+)\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)"
)
_JAVA_IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)\.([A-Za-z_]\w*)\s*;")
_JAVA_TYPE_TOKEN_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\b")
_QUERY_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


@dataclass(frozen=True)
class SymbolDef:
    kind: str       # class | interface | record | enum | def | method
    name: str
    signature: str
    line: int
    parent: str | None = None


@dataclass
class FileOutline:
    rel_path: str
    language: str
    symbols: list[SymbolDef] = field(default_factory=list)
    references: set[str] = field(default_factory=set)
    score: float = 0.0


class RepoMapConfig(BaseModel):
    max_tokens: int = Field(default=1500, ge=200)
    min_files_for_map: int = Field(default=0, ge=0)
    max_files: int = Field(default=30, ge=1)
    max_symbols_per_file: int = Field(default=25, ge=1)
    chars_per_token: int = Field(default=4, ge=1)
    pagerank_damping: float = Field(default=0.85, gt=0.0, lt=1.0)
    pagerank_iterations: int = Field(default=20, ge=1)
    query_boost: float = Field(default=2.5, ge=1.0)


def extract_python_outline(rel_path: str, source: str) -> FileOutline:
    """Extract classes, functions, methods, and referenced identifiers from Python source via ast."""
    outline = FileOutline(rel_path=rel_path, language="python")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return outline

    def _format_args(args: ast.arguments) -> str:
        names = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
        if args.vararg:
            names.append(f"*{args.vararg.arg}")
        names.extend(a.arg for a in args.kwonlyargs)
        if args.kwarg:
            names.append(f"**{args.kwarg.arg}")
        return ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
            sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
            outline.symbols.append(SymbolDef(kind="class", name=node.name, signature=sig, line=node.lineno))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    msig = f"{prefix} {item.name}({_format_args(item.args)})"
                    outline.symbols.append(
                        SymbolDef(kind="method", name=item.name, signature=msig, line=item.lineno, parent=node.name)
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            fsig = f"{prefix} {node.name}({_format_args(node.args)})"
            outline.symbols.append(SymbolDef(kind="def", name=node.name, signature=fsig, line=node.lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            outline.references.add(node.id)
        elif isinstance(node, ast.Attribute):
            outline.references.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                outline.references.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                outline.references.add(alias.name.split(".")[-1])

    return outline


def extract_java_outline(rel_path: str, source: str) -> FileOutline:
    """Extract classes, interfaces, records, enums, method signatures, and type refs from Java source."""
    outline = FileOutline(rel_path=rel_path, language="java")
    current_type: str | None = None
    in_block_comment = False

    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line
        if in_block_comment:
            if "*/" in line:
                line = line.split("*/", 1)[1]
                in_block_comment = False
            else:
                continue
        if "/*" in line:
            before, after = line.split("/*", 1)
            if "*/" in after:
                line = before + after.split("*/", 1)[1]
            else:
                line = before
                in_block_comment = True
        if "//" in line:
            line = line.split("//", 1)[0]

        stripped = line.strip()
        if not stripped:
            continue

        if imp_match := _JAVA_IMPORT_RE.match(line):
            outline.references.add(imp_match.group(2))
            continue

        if type_match := _JAVA_TYPE_RE.match(line):
            kind, name = type_match.group(1), type_match.group(2)
            current_type = name
            outline.symbols.append(SymbolDef(kind=kind, name=name, signature=f"{kind} {name}", line=lineno))
            for tok in _JAVA_TYPE_TOKEN_RE.findall(line):
                if tok != name:
                    outline.references.add(tok)
            continue

        if method_match := _JAVA_METHOD_RE.match(line):
            ret_type = " ".join(method_match.group(1).split())
            method_name = method_match.group(2)
            params = " ".join(method_match.group(3).split())
            if method_name not in {"if", "for", "while", "switch", "catch", "new", "return"}:
                sig = f"{ret_type} {method_name}({params[:80]})"
                outline.symbols.append(
                    SymbolDef(kind="method", name=method_name, signature=sig, line=lineno, parent=current_type)
                )

        for tok in _JAVA_TYPE_TOKEN_RE.findall(line):
            outline.references.add(tok)

    return outline


class RepoMapGenerator:
    """Aider-inspired structural RepoMap generator with cross-file PageRank and Issue-mention boosting."""

    def __init__(self, config: RepoMapConfig | None = None) -> None:
        self.config = config or RepoMapConfig()

    def scan_repository(self, root_dir: Path | str) -> list[FileOutline]:
        root = Path(root_dir).resolve()
        outlines: list[FileOutline] = []

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in DEFAULT_IGNORE_DIRS for part in rel_parts):
                continue

            suffix = path.suffix.lower()
            if suffix not in {".py", ".java"}:
                continue

            try:
                source = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            rel_path = "/".join(rel_parts)
            if suffix == ".py":
                outline = extract_python_outline(rel_path, source)
            else:
                outline = extract_java_outline(rel_path, source)

            if outline.symbols:
                outlines.append(outline)

        return outlines

    def rank_outlines(self, outlines: list[FileOutline], *, query_text: str = "") -> list[FileOutline]:
        if not outlines:
            return []

        symbol_to_files: dict[str, set[str]] = defaultdict(set)
        file_map: dict[str, FileOutline] = {}
        for outline in outlines:
            file_map[outline.rel_path] = outline
            for sym in outline.symbols:
                if len(sym.name) >= 3:
                    symbol_to_files[sym.name].add(outline.rel_path)

        # Build directed reference graph: referrer -> referenced definer
        outgoing: dict[str, list[str]] = defaultdict(list)
        incoming: dict[str, list[str]] = defaultdict(list)
        for outline in outlines:
            targets: set[str] = set()
            for ref in outline.references:
                for target_file in symbol_to_files.get(ref, ()):
                    if target_file != outline.rel_path:
                        targets.add(target_file)
            outgoing[outline.rel_path] = sorted(targets)
            for tgt in targets:
                incoming[tgt].append(outline.rel_path)

        # Personalization vector boosted by identifiers / filenames mentioned in the Issue query
        query_tokens = set(_QUERY_IDENT_RE.findall(query_text))
        query_lower = query_text.lower()
        personalization: dict[str, float] = {}
        for outline in outlines:
            weight = 1.0
            stem = Path(outline.rel_path).stem.lower()
            if stem and len(stem) >= 3 and stem in query_lower:
                weight *= self.config.query_boost
            elif any(sym.name in query_tokens for sym in outline.symbols):
                weight *= self.config.query_boost
            personalization[outline.rel_path] = weight

        total_p = sum(personalization.values()) or 1.0
        for k in personalization:
            personalization[k] /= total_p

        # Iterative PageRank
        scores = dict(personalization)
        d = self.config.pagerank_damping
        for _ in range(self.config.pagerank_iterations):
            new_scores: dict[str, float] = {}
            dangling_sum = sum(scores[f] for f in file_map if not outgoing[f])
            for f in file_map:
                rank_from_in = sum(scores[src] / len(outgoing[src]) for src in incoming[f])
                new_scores[f] = (1.0 - d) * personalization[f] + d * (rank_from_in + dangling_sum * personalization[f])
            scores = new_scores

        for f, outline in file_map.items():
            outline.score = scores[f]

        return sorted(outlines, key=lambda o: (-o.score, o.rel_path))

    def render(self, root_dir: Path | str, *, query_text: str = "") -> str:
        """Scan, rank, and render a token-budgeted <repo_map> summary string."""
        outlines = self.scan_repository(root_dir)
        if not outlines or len(outlines) < self.config.min_files_for_map:
            return ""
        ranked = self.rank_outlines(outlines, query_text=query_text)

        char_budget = self.config.max_tokens * self.config.chars_per_token
        blocks: list[str] = ["<repo_map>"]
        used_chars = len(blocks[0]) + len("\n</repo_map>")

        for outline in ranked[: self.config.max_files]:
            file_lines = [f"{outline.rel_path}:"]
            for sym in outline.symbols[: self.config.max_symbols_per_file]:
                indent = "    " if sym.parent else "  "
                file_lines.append(f"{indent}L{sym.line}: {sym.signature}")
            block = "\n".join(file_lines)
            if used_chars + len(block) + 1 > char_budget:
                break
            blocks.append(block)
            used_chars += len(block) + 1

        blocks.append("</repo_map>")
        return "\n".join(blocks)
