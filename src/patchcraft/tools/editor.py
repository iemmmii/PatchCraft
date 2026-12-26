from __future__ import annotations

import shutil
import subprocess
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


@dataclass(frozen=True)
class BatchEditResult:
    ok: bool
    applied_files: list[str]
    backup_ids: dict[str, str]
    message: str
    rolled_back: bool = False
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
        self._backup_index: dict[str, tuple[Path, Path | None]] = {}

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

    def create_file(self, file_path: str | Path, content: str, *, overwrite: bool = False) -> EditResult:
        """Safely create a new file inside workspace with overwrite protection, rollback support, and AST diagnostics."""
        target = self._resolve_safe(file_path)
        existed = target.exists()
        if existed and not overwrite:
            return EditResult(
                ok=False,
                file_path=str(file_path),
                message=f"File already exists: {file_path}. Use str_replace/apply_batch or pass overwrite=true.",
            )
        if existed and target.is_dir():
            return EditResult(ok=False, file_path=str(file_path), message=f"Target path is a directory: {file_path}")

        backup_id = f"bak_{uuid.uuid4().hex[:10]}"
        if existed:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path: Path | None = self.backup_dir / f"{backup_id}_{target.name}"
            shutil.copy2(target, backup_path)
        else:
            backup_path = None
        self._backup_index[backup_id] = (target, backup_path)

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

        diagnostics = self._run_diagnostics(target)
        diag_text = format_diagnostics(diagnostics)
        rel = str(target.relative_to(self.workspace_root)).replace("\\", "/")
        verb = "Overwrote" if existed else "Created"
        msg = f"{verb} {rel} ({len(content.splitlines())} lines, backup_id={backup_id})."
        if diag_text:
            msg = f"{msg}\n{diag_text}"
        return EditResult(
            ok=True,
            file_path=rel,
            message=msg,
            backup_id=backup_id,
            diagnostics=diagnostics,
        )

    def rollback(self, backup_id: str) -> EditResult:
        entry = self._backup_index.get(backup_id)
        if entry is None:
            return EditResult(ok=False, file_path="", message=f"Unknown backup_id: {backup_id}")
        target, backup_path = entry
        rel = str(target.relative_to(self.workspace_root)).replace("\\", "/")
        if backup_path is None:
            if target.is_file():
                target.unlink()
            return EditResult(
                ok=True,
                file_path=rel,
                message=f"Rolled back created file {rel} (removed file for backup {backup_id}).",
                backup_id=backup_id,
            )
        if not backup_path.is_file():
            return EditResult(ok=False, file_path=str(target), message=f"Backup file missing: {backup_path}")
        shutil.copy2(backup_path, target)
        return EditResult(
            ok=True,
            file_path=rel,
            message=f"Rolled back {rel} to backup {backup_id}.",
            backup_id=backup_id,
        )

    def apply_batch(
        self,
        edits: list[dict[str, str]],
        *,
        fail_on_syntax_error: bool = True,
    ) -> BatchEditResult:
        """Apply multiple exact replacements across one or more files as an all-or-nothing transaction.

        1. Validates path safety and simulates every replacement in memory before touching disk.
        2. Backs up every touched file, writes updated buffers, and runs Tree-sitter/AST diagnostics.
        3. If `fail_on_syntax_error=True` and ANY touched file introduces syntax errors, atomically
           rolls back ALL files to their pre-transaction backups.
        """
        if not edits:
            return BatchEditResult(
                ok=False,
                applied_files=[],
                backup_ids={},
                message="Batch edit list must be non-empty.",
            )

        staged_buffers: dict[Path, str] = {}
        original_buffers: dict[Path, str] = {}
        ordered_targets: list[Path] = []

        # Phase 1: Validate all edits in memory (zero disk mutation on failure)
        for idx, spec in enumerate(edits, start=1):
            raw_path = spec.get("path", "")
            old_str = spec.get("old_str", "")
            new_str = spec.get("new_str", "")
            if not raw_path or not old_str:
                return BatchEditResult(
                    ok=False,
                    applied_files=[],
                    backup_ids={},
                    message=f"Batch edit #{idx} requires non-empty 'path' and 'old_str'.",
                )
            target = self._resolve_safe(raw_path)
            if not target.is_file():
                return BatchEditResult(
                    ok=False,
                    applied_files=[],
                    backup_ids={},
                    message=f"Batch edit #{idx} failed: file not found '{raw_path}'.",
                )
            if target not in staged_buffers:
                original = target.read_text(encoding="utf-8")
                original_buffers[target] = original
                staged_buffers[target] = original
                ordered_targets.append(target)

            current = staged_buffers[target]
            occurrences = current.count(old_str)
            if occurrences != 1:
                return BatchEditResult(
                    ok=False,
                    applied_files=[],
                    backup_ids={},
                    message=(
                        f"Batch edit #{idx} on '{raw_path}' aborted transaction: expected 1 unique match for old_str, "
                        f"found {occurrences}. Zero files modified."
                    ),
                )
            staged_buffers[target] = current.replace(old_str, new_str, 1)

        # Phase 2: Persist pre-transaction backups and write all touched files
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        backup_ids: dict[str, str] = {}
        for target in ordered_targets:
            rel = str(target.relative_to(self.workspace_root)).replace("\\", "/")
            backup_id = f"bak_{uuid.uuid4().hex[:10]}"
            backup_path = self.backup_dir / f"{backup_id}_{target.name}"
            shutil.copy2(target, backup_path)
            self._backup_index[backup_id] = (target, backup_path)
            backup_ids[rel] = backup_id

        try:
            for target in ordered_targets:
                target.write_text(staged_buffers[target], encoding="utf-8")
        except Exception as exc:
            for target, orig_text in original_buffers.items():
                target.write_text(orig_text, encoding="utf-8")
            return BatchEditResult(
                ok=False,
                applied_files=[],
                backup_ids=backup_ids,
                rolled_back=True,
                message=f"Batch write error ({exc}); atomically rolled back all {len(ordered_targets)} file(s).",
            )

        # Phase 3: Cross-file syntax diagnostics -> atomic rollback if any touched file is broken
        all_diags: list[DiagnosticIssue] = []
        for target in ordered_targets:
            all_diags.extend(self._run_diagnostics(target))

        rel_files = [str(t.relative_to(self.workspace_root)).replace("\\", "/") for t in ordered_targets]
        if fail_on_syntax_error and all_diags:
            for target, orig_text in original_buffers.items():
                target.write_text(orig_text, encoding="utf-8")
            diag_text = format_diagnostics(all_diags)
            return BatchEditResult(
                ok=False,
                applied_files=[],
                backup_ids=backup_ids,
                rolled_back=True,
                diagnostics=all_diags,
                message=(
                    f"Batch transaction ROLLED BACK across {len(rel_files)} file(s) ({', '.join(rel_files)}) "
                    f"due to syntax diagnostics:\n{diag_text}"
                ),
            )

        msg = f"Committed atomic batch edit across {len(rel_files)} file(s): {', '.join(rel_files)}."
        if all_diags:
            msg = f"{msg}\n{format_diagnostics(all_diags)}"
        return BatchEditResult(
            ok=True,
            applied_files=rel_files,
            backup_ids=backup_ids,
            rolled_back=False,
            diagnostics=all_diags,
            message=msg,
        )

    def diff_summary(self, *, max_chars: int = 4000) -> str:
        """Return a concise git diff --stat + unified diff preview for workspace inspection."""
        if not (self.workspace_root / ".git").exists():
            return "[DIFF] Workspace is not a git repository."
        stat = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        diff = subprocess.run(
            ["git", "diff"],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        stat_text = stat.stdout.strip()
        diff_text = diff.stdout.strip()
        if not stat_text and not diff_text:
            return "[DIFF] Working tree clean (no tracked modifications)."
        combined = f"[DIFF STAT]\n{stat_text}\n\n[UNIFIED DIFF]\n{diff_text}"
        if len(combined) > max_chars:
            combined = combined[:max_chars] + f"\n... [truncated {len(combined) - max_chars} chars]"
        return combined

    def _run_diagnostics(self, target: Path) -> list[DiagnosticIssue]:
        suffix = target.suffix.lower()
        if suffix == ".java":
            ts_issues = check_treesitter_syntax(target, "java")
            if ts_issues is not None:
                return ts_issues
            return check_java_basic_syntax(target)
        return check_syntax(target)
