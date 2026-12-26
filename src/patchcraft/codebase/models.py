from __future__ import annotations

from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class SymbolDef:
    kind: str  # class | interface | record | enum | def | method
    name: str
    signature: str
    line: int
    parent: str | None = None
    end_line: int | None = None


@dataclass
class FileOutline:
    rel_path: str
    language: str
    symbols: list[SymbolDef] = field(default_factory=list)
    references: set[str] = field(default_factory=set)
    score: float = 0.0
