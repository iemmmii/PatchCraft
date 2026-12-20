from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from patchcraft.codebase.diagnostics import (
    DiagnosticIssue,
    check_python_syntax,
    check_syntax,
    check_treesitter_syntax,
    format_diagnostics,
)


@dataclass(frozen=True)
class EditResult:
    ok: bool
    file_path: str
    message: str
    backup_id: str | None = None
    diagnostics: list[DiagnosticIssue] = ()  # type: ignore[assignment]


def check_java_basic_syntax(file_path: Path) -> list[DiagnosticIssue]:
    """Fast zero-JVM balanced-delimiter check for Java files (catches missing braces/parens immediately)."""
    if not file_path.is_file() or file_path.suffix.lower() != ".java":
        return []
    text = file_path.read_text(encoding="utf-8", errors="replace")
    stack: list[tuple[str, int]] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {"}": "{", ")": "(", "]": "["}
    in_string = False
    in_char = False
    escape = False
    in_block_comment = False

    for lineno, line in enumerate(text.splitlines(), start=1):
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if not in_string and not in_char:
                if ch == "/" and nxt == "/":
                    break
                if ch == "/" and nxt == "*":
                    in_block_comment = True
                    i += 2
                    continue
            if escape:
                escape = False
                i += 1
                continue
            if ch == "\\" and (in_string or in_char):
                escape = True
                i += 1
                continue
            if ch == '"' and not in_char:
                in_string = not in_string
            elif ch == "'" and not in_string:
                in_char = not in_char
            elif not in_string and not in_char:
                if ch in pairs:
                    stack.append((ch, lineno))
                elif ch in closing:
                    if not stack or stack[-1][0] != closing[ch]:
                        return [
                            DiagnosticIssue(
                                file_path=str(file_path),
                                line=lineno,
                                message=f"Unmatched closing delimiter '{ch}'",
                            )
                        ]
                    stack.pop()
            i += 1

    if stack:
        open_ch, open_line = stack[-1]
        return [
            DiagnosticIssue(
                file_path=str(file_path),
                line=open_line,
                message=f"Unclosed delimiter '{open_ch}' opened at line {open_line}",
            )
        ]
    return []


class StructuredFileEditor:
    """Safe, deterministic file editor with unique-match enforcement, automatic backup/rollback,
    and zero-turn post-edit syntax diagnostics for Python and Java files.
    """

    def __init__(self, workspace_root: Path | str, *, backup_dirname: str = ".patchcraft_backups") -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.backup_dir = self.workspace_root / backup_dirname
        self._backup_index: dict[str, tuple[Path, Path]] = {}

    def _resolve_safe(self, rel_or_abs: str | Path) -> Path:
        raw = Path(rel_or_abs)
        target = raw.resolve() if raw.is_absolute() else (self.workspace_root / raw).resolve()
        try:
            target.relative_to(self.workspace_root)
        except ValueError as exc:
            raise PermissionError(f"Path escapes workspace root: {rel_or_abs}") from exc
        return target

    def view_range(self, file_path: str | Path, start_line: int = 1, end_line: int = 120) -> str:
        target = self._resolve_safe(file_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = min(len(lines), max(start, end_line))
        rendered = [f"L{idx:04d}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"--- {target.relative_to(self.workspace_root)} (lines {start}-{end} of {len(lines)}) ---"
        return "\n".join([header, *rendered])

    def str_replace(self, file_path: str | Path, old_str: str, new_str: str) -> EditResult:
        target = self._resolve_safe(file_path)
        if not target.is_file():
            return EditResult(ok=False, file_path=str(file_path), message=f"File not found: {file_path}")
        if not old_str:
            return EditResult(ok=False, file_path=str(file_path), message="old_str must be non-empty")

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_str)
        if occurrences == 0:
            return EditResult(
                ok=False,
                file_path=str(file_path),
                message="old_str not found in file; re-inspect the target line range before editing.",
            )
        if occurrences > 1:
            line_hits: list[int] = []
            offset = 0
            while True:
                idx = content.find(old_str, offset)
                if idx == -1:
                    break
                line_hits.append(content.count("\n", 0, idx) + 1)
                offset = idx + len(old_str)
            return EditResult(
                ok=False,
                file_path=str(file_path),
                message=(
                    f"Ambiguous edit: old_str matched {occurrences} times at lines {line_hits}. "
                    "Provide more surrounding context so the match is unique."
                ),
            )

        # Persist atomic pre-edit backup
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        backup_id = f"bak_{uuid.uuid4().hex[:10]}"
        backup_path = self.backup_dir / f"{backup_id}_{target.name}"
        shutil.copy2(target, backup_path)
        self._backup_index[backup_id] = (target, backup_path)

        updated = content.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")

        diagnostics = self._run_diagnostics(target)
        diag_text = format_diagnostics(diagnostics)
        msg = f"Applied unique replacement to {target.relative_to(self.workspace_root)} (backup_id={backup_id})."
        if diag_text:
            msg = f"{msg}\n{diag_text}"

        return EditResult(
            ok=True,
            file_path=str(target.relative_to(self.workspace_root)),
            message=msg,
            backup_id=backup_id,
            diagnostics=diagnostics,
        )

    def rollback(self, backup_id: str) -> EditResult:
        entry = self._backup_index.get(backup_id)
        if entry is None:
            return EditResult(ok=False, file_path="", message=f"Unknown backup_id: {backup_id}")
        target, backup_path = entry
        if not backup_path.is_file():
            return EditResult(ok=False, file_path=str(target), message=f"Backup file missing: {backup_path}")
        shutil.copy2(backup_path, target)
        return EditResult(
            ok=True,
            file_path=str(target.relative_to(self.workspace_root)),
            message=f"Rolled back {target.relative_to(self.workspace_root)} to backup {backup_id}.",
            backup_id=backup_id,
        )

    def _run_diagnostics(self, target: Path) -> list[DiagnosticIssue]:
        suffix = target.suffix.lower()
        if suffix == ".java":
            ts_issues = check_treesitter_syntax(target, "java")
            if ts_issues is not None:
                return ts_issues
            return check_java_basic_syntax(target)
        return check_syntax(target)
