from __future__ import annotations

import difflib
import fnmatch
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.codebase.diagnostics import check_syntax, check_treesitter_syntax
from patchcraft.codebase.repo_map import DEFAULT_IGNORE_DIRS
from patchcraft.codebase.treesitter_extractor import _load_ts_language
from patchcraft.tools.editor import check_java_basic_syntax

_VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_EXT_TO_LANG = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
}
_TS_IDENT_NODE_TYPES = frozenset(
    {
        "identifier",
        "type_identifier",
        "property_identifier",
        "shorthand_property_identifier",
        "shorthand_property_identifier_pattern",
        "field_identifier",
    }
)


class RenameFileChange(BaseModel):
    rel_path: str
    language: str
    occurrences: int
    lines: list[int] = Field(default_factory=list)


class RenameResult(BaseModel):
    ok: bool
    old_name: str
    new_name: str
    dry_run: bool
    rolled_back: bool = False
    total_occurrences: int = 0
    files_changed: list[RenameFileChange] = Field(default_factory=list)
    diff_preview: str = ""
    message: str = ""

    def format_text(self) -> str:
        mode = "DRY-RUN PREVIEW" if self.dry_run else ("ROLLED BACK" if self.rolled_back else "APPLIED")
        lines = [
            f"[AST RENAME SYMBOL: {mode}] `{self.old_name}` -> `{self.new_name}` "
            f"({self.total_occurrences} occurrence(s) across {len(self.files_changed)} file(s))"
        ]
        for fc in self.files_changed:
            ln_str = ",".join(str(x) for x in fc.lines[:12])
            lines.append(f"  - {fc.rel_path} [{fc.language}]: {fc.occurrences} hit(s) (lines: {ln_str})")
        if self.message:
            lines.append(f"  Note: {self.message}")
        if self.diff_preview:
            preview = self.diff_preview[:3000]
            lines.append("\n" + preview)
        return "\n".join(lines)


class AstSymbolRenamer:
    """Tree-sitter AST-precision multi-file symbol refactoring engine with atomic syntax rollback.

    Targets ONLY identifier AST leaf nodes (Python, Java, TypeScript/TSX) so comments, string
    literals, and partial substring identifiers (e.g. `compute_fee_legacy` when renaming `compute_fee`)
    are strictly untouched.
    """

    def __init__(self, workspace_root: Path | str, *, max_file_bytes: int = 512 * 1024) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.max_file_bytes = max_file_bytes

    def _iter_target_files(self, scope_glob: str = "") -> list[Path]:
        files: list[Path] = []
        clean_glob = scope_glob.strip().replace("\\", "/")
        for root, dirs, filenames in os.walk(self.workspace_root):
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS and not d.startswith(".patchcraft_"))
            for fname in sorted(filenames):
                p = Path(root) / fname
                if p.suffix.lower() not in _EXT_TO_LANG:
                    continue
                rel = p.relative_to(self.workspace_root).as_posix()
                if clean_glob and not (fnmatch.fnmatch(rel, clean_glob) or fnmatch.fnmatch(fname, clean_glob)):
                    continue
                try:
                    if p.stat().st_size <= self.max_file_bytes:
                        files.append(p)
                except OSError:
                    continue
        return files

    @staticmethod
    def _find_ts_identifier_spans(src_bytes: bytes, old_bytes: bytes, lang_name: str) -> list[tuple[int, int, int]] | None:
        lang = _load_ts_language(lang_name)
        if lang is None:
            return None
        from tree_sitter import Parser

        parser = Parser(lang)
        tree = parser.parse(src_bytes)
        spans: list[tuple[int, int, int]] = []
        stack: list[Any] = [tree.root_node]
        while stack:
            node = stack.pop()
            if node.type in _TS_IDENT_NODE_TYPES and node.child_count == 0:
                if src_bytes[node.start_byte : node.end_byte] == old_bytes:
                    spans.append((node.start_byte, node.end_byte, node.start_point[0] + 1))
            else:
                for child in node.children:
                    stack.append(child)
        spans.sort(key=lambda item: item[0])
        return spans

    @staticmethod
    def _find_fallback_spans(source: str, old_name: str) -> list[tuple[int, int, int]]:
        pattern = re.compile(rf"\b{re.escape(old_name)}\b")
        spans: list[tuple[int, int, int]] = []
        offset = 0
        for line_no, line in enumerate(source.splitlines(keepends=True), start=1):
            code_part = line.split("//", 1)[0]
            for m in pattern.finditer(code_part):
                spans.append((offset + m.start(), offset + m.end(), line_no))
            offset += len(line)
        return spans

    def rename(
        self,
        old_name: str,
        new_name: str,
        *,
        scope_glob: str = "",
        dry_run: bool = False,
        fail_on_syntax_error: bool = True,
    ) -> RenameResult:
        old_clean = old_name.strip()
        new_clean = new_name.strip()
        if not _VALID_IDENT_RE.match(old_clean):
            raise ValueError(f"Invalid old_name identifier: '{old_name}'")
        if not _VALID_IDENT_RE.match(new_clean):
            raise ValueError(f"Invalid new_name identifier: '{new_name}'")
        if old_clean == new_clean:
            raise ValueError("old_name and new_name must differ.")

        old_bytes = old_clean.encode("utf-8")
        new_bytes = new_clean.encode("utf-8")

        staged: dict[Path, str] = {}
        originals: dict[Path, str] = {}
        changes: list[RenameFileChange] = []
        diff_chunks: list[str] = []
        total_hits = 0

        for fpath in self._iter_target_files(scope_glob=scope_glob):
            lang = _EXT_TO_LANG[fpath.suffix.lower()]
            rel = fpath.relative_to(self.workspace_root).as_posix()
            orig_text = fpath.read_text(encoding="utf-8", errors="replace")
            src_bytes = orig_text.encode("utf-8")

            spans = self._find_ts_identifier_spans(src_bytes, old_bytes, lang) if lang in ("python", "java", "typescript", "tsx") else None
            if spans is not None:
                if not spans:
                    continue
                mutated = bytearray(src_bytes)
                for start_b, end_b, _ in sorted(spans, key=lambda x: x[0], reverse=True):
                    mutated[start_b:end_b] = new_bytes
                new_text = mutated.decode("utf-8")
                hit_lines = sorted({ln for _, _, ln in spans})
                hit_count = len(spans)
            else:
                fspans = self._find_fallback_spans(orig_text, old_clean)
                if not fspans:
                    continue
                chars = list(orig_text)
                for start_c, end_c, _ in sorted(fspans, key=lambda x: x[0], reverse=True):
                    chars[start_c:end_c] = list(new_clean)
                new_text = "".join(chars)
                hit_lines = sorted({ln for _, _, ln in fspans})
                hit_count = len(fspans)

            if new_text == orig_text:
                continue
            originals[fpath] = orig_text
            staged[fpath] = new_text
            total_hits += hit_count
            changes.append(RenameFileChange(rel_path=rel, language=lang, occurrences=hit_count, lines=hit_lines))
            udiff = "".join(
                difflib.unified_diff(
                    orig_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            diff_chunks.append(udiff)

        diff_preview = "\n".join(c.rstrip("\n") for c in diff_chunks if c.strip())
        if not staged:
            return RenameResult(
                ok=True,
                old_name=old_clean,
                new_name=new_clean,
                dry_run=dry_run,
                total_occurrences=0,
                files_changed=[],
                diff_preview="",
                message=f"No AST identifier occurrences of '{old_clean}' found.",
            )

        if dry_run:
            return RenameResult(
                ok=True,
                old_name=old_clean,
                new_name=new_clean,
                dry_run=True,
                total_occurrences=total_hits,
                files_changed=changes,
                diff_preview=diff_preview,
                message="Dry-run preview complete; zero files modified.",
            )

        def _restore_all() -> None:
            for tgt, text in originals.items():
                tgt.write_text(text, encoding="utf-8")

        try:
            for tgt, new_text in staged.items():
                tgt.write_text(new_text, encoding="utf-8")
        except Exception as exc:
            _restore_all()
            return RenameResult(
                ok=False,
                old_name=old_clean,
                new_name=new_clean,
                dry_run=False,
                rolled_back=True,
                message=f"Write failed ({exc}); rolled back all {len(originals)} file(s).",
            )

        if fail_on_syntax_error:
            syntax_errors: list[str] = []
            for tgt in staged:
                if tgt.suffix.lower() == ".java":
                    issues = check_treesitter_syntax(tgt, "java")
                    if issues is None:
                        issues = check_java_basic_syntax(tgt)
                else:
                    issues = check_syntax(tgt)
                for iss in issues:
                    syntax_errors.append(f"{tgt.relative_to(self.workspace_root).as_posix()}:{iss.line}: {iss.message}")
            if syntax_errors:
                _restore_all()
                return RenameResult(
                    ok=False,
                    old_name=old_clean,
                    new_name=new_clean,
                    dry_run=False,
                    rolled_back=True,
                    message="Syntax error introduced; atomically rolled back all files:\n" + "\n".join(syntax_errors[:8]),
                )

        return RenameResult(
            ok=True,
            old_name=old_clean,
            new_name=new_clean,
            dry_run=False,
            total_occurrences=total_hits,
            files_changed=changes,
            diff_preview=diff_preview,
            message=f"Atomically renamed '{old_clean}' -> '{new_clean}' across {len(changes)} file(s).",
        )
