from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

from patchcraft.codebase.diagnostics import (
    DiagnosticIssue,
    check_python_syntax,
    check_syntax,
    check_treesitter_syntax,
    format_diagnostics,
)
from patchcraft.codebase.lsp_diagnostics import LspDiagnosticsClient, SemanticDiagnostic, StaticDiagnosticsEngine


@dataclass(frozen=True)
class EditResult:
    ok: bool
    file_path: str
    message: str
    backup_id: str | None = None
    diagnostics: list[DiagnosticIssue] = ()  # type: ignore[assignment]
    semantic_warnings: list[str] = ()  # type: ignore[assignment]


@dataclass(frozen=True)
class BatchEditResult:
    ok: bool
    applied_files: list[str]
    backup_ids: dict[str, str]
    message: str
    rolled_back: bool = False
    diagnostics: list[DiagnosticIssue] = ()  # type: ignore[assignment]
    semantic_warnings: list[str] = ()  # type: ignore[assignment]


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

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        backup_dirname: str = ".patchcraft_backups",
        enable_semantic_lint: bool = False,
        semantic_lint_javac: bool = False,
        lsp_client: LspDiagnosticsClient | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.backup_dir = self.workspace_root / backup_dirname
        self.enable_semantic_lint = enable_semantic_lint
        self.semantic_lint_javac = semantic_lint_javac
        self.lsp_client = lsp_client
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
        sem_warnings = self._run_semantic_lint([target]) if not diagnostics else []
        msg = f"Applied unique replacement to {target.relative_to(self.workspace_root)} (backup_id={backup_id})."
        if diag_text:
            msg = f"{msg}\n{diag_text}"
        if sem_warnings:
            msg = f"{msg}\n" + "\n".join(sem_warnings)

        return EditResult(
            ok=True,
            file_path=str(target.relative_to(self.workspace_root)),
            message=msg,
            backup_id=backup_id,
            diagnostics=diagnostics,
            semantic_warnings=sem_warnings,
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
        sem_warnings = self._run_semantic_lint([target]) if not diagnostics else []
        rel = str(target.relative_to(self.workspace_root)).replace("\\", "/")
        verb = "Overwrote" if existed else "Created"
        msg = f"{verb} {rel} ({len(content.splitlines())} lines, backup_id={backup_id})."
        if diag_text:
            msg = f"{msg}\n{diag_text}"
        if sem_warnings:
            msg = f"{msg}\n" + "\n".join(sem_warnings)
        return EditResult(
            ok=True,
            file_path=rel,
            message=msg,
            backup_id=backup_id,
            diagnostics=diagnostics,
            semantic_warnings=sem_warnings,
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

        sem_warnings = self._run_semantic_lint(ordered_targets) if not all_diags else []
        msg = f"Committed atomic batch edit across {len(rel_files)} file(s): {', '.join(rel_files)}."
        if all_diags:
            msg = f"{msg}\n{format_diagnostics(all_diags)}"
        if sem_warnings:
            msg = f"{msg}\n" + "\n".join(sem_warnings)
        return BatchEditResult(
            ok=True,
            applied_files=rel_files,
            backup_ids=backup_ids,
            rolled_back=False,
            diagnostics=all_diags,
            semantic_warnings=sem_warnings,
            message=msg,
        )

    def apply_unified_diff(
        self,
        diff_text: str,
        *,
        fail_on_syntax_error: bool = True,
    ) -> BatchEditResult:
        """Atomically apply a standard multi-file unified diff inside workspace with syntax rollback.

        Pure-Python implementation (zero external `patch` binary dependency):
        1. Validates every target path stays inside `workspace_root` (blocks `../` and absolute escapes).
        2. Applies every hunk in memory first with exact line verification (zero disk writes on mismatch).
        3. Persists pre-apply backups, writes updated/new files, runs Tree-sitter/AST diagnostics, and
           atomically restores/removes all touched files if syntax checks fail.
        """
        if not diff_text or not diff_text.strip():
            return BatchEditResult(ok=False, applied_files=[], backup_ids={}, message="Empty unified diff.")

        raw_lines = diff_text.splitlines()
        file_patches: list[tuple[str, bool, list[tuple[int, list[str]]]]] = []
        i = 0
        n = len(raw_lines)
        while i < n:
            line = raw_lines[i]
            if line.startswith("--- "):
                old_hdr = line[4:].strip().split("\t", 1)[0]
                if i + 1 >= n or not raw_lines[i + 1].startswith("+++ "):
                    return BatchEditResult(
                        ok=False, applied_files=[], backup_ids={}, message=f"Malformed diff: missing '+++ ' after '{line}'"
                    )
                new_hdr = raw_lines[i + 1][4:].strip().split("\t", 1)[0]
                is_new_file = old_hdr == "/dev/null"
                if new_hdr == "/dev/null":
                    return BatchEditResult(
                        ok=False, applied_files=[], backup_ids={}, message="File deletion via apply_unified_diff is not permitted."
                    )
                rel_path = new_hdr[2:] if new_hdr.startswith("b/") else new_hdr
                i += 2
                hunks: list[tuple[int, list[str]]] = []
                while i < n and not raw_lines[i].startswith(("diff --git ", "--- ")):
                    hm = _HUNK_HEADER_RE.match(raw_lines[i])
                    if hm:
                        old_start = int(hm.group(1))
                        i += 1
                        hunk_body: list[str] = []
                        while i < n and not raw_lines[i].startswith(("@@ ", "diff --git ", "--- ")):
                            if raw_lines[i].startswith("\\ No newline at end of file"):
                                i += 1
                                continue
                            hunk_body.append(raw_lines[i])
                            i += 1
                        hunks.append((old_start, hunk_body))
                    else:
                        i += 1
                if not hunks:
                    return BatchEditResult(
                        ok=False, applied_files=[], backup_ids={}, message=f"No hunks found for '{rel_path}'."
                    )
                file_patches.append((rel_path, is_new_file, hunks))
            else:
                i += 1

        if not file_patches:
            return BatchEditResult(
                ok=False, applied_files=[], backup_ids={}, message="No valid unified diff file headers ('--- '/'+++ ') found."
            )

        staged_buffers: dict[Path, str] = {}
        original_buffers: dict[Path, str | None] = {}
        ordered_targets: list[Path] = []

        # Phase 1: Validate paths & apply all hunks purely in memory
        for rel_path, is_new_file, hunks in file_patches:
            norm_rel = rel_path.replace("\\", "/")
            if norm_rel.startswith("/") or ".." in Path(norm_rel).parts:
                raise PermissionError(f"Path escapes workspace root: {rel_path}")
            target = self._resolve_safe(norm_rel)
            if is_new_file:
                if target.exists() or target in staged_buffers:
                    return BatchEditResult(
                        ok=False, applied_files=[], backup_ids={}, message=f"Diff attempts to create existing file '{rel_path}'."
                    )
                src_lines: list[str] = []
                original_buffers[target] = None
            elif target in staged_buffers:
                src_lines = staged_buffers[target].splitlines()
            else:
                if not target.is_file():
                    return BatchEditResult(
                        ok=False, applied_files=[], backup_ids={}, message=f"Patch target file not found: '{rel_path}'."
                    )
                orig_text = target.read_text(encoding="utf-8")
                original_buffers[target] = orig_text
                src_lines = orig_text.splitlines()

            out_lines: list[str] = []
            cursor = 0  # 0-based index into src_lines
            for hunk_idx, (old_start, hunk_body) in enumerate(hunks, start=1):
                expected_old = [ln[1:] for ln in hunk_body if ln.startswith((" ", "-")) or ln == ""]
                target_idx = max(0, old_start - 1) if old_start > 0 else cursor

                # Locate hunk at expected line or within small fuzzy window (+/- 20 lines)
                matched_at: int | None = None
                if not expected_old:
                    matched_at = min(len(src_lines), target_idx)
                else:
                    candidates = [target_idx]
                    for delta in range(1, 21):
                        if target_idx - delta >= cursor:
                            candidates.append(target_idx - delta)
                        if target_idx + delta <= len(src_lines):
                            candidates.append(target_idx + delta)
                    for pos in candidates:
                        if pos >= cursor and src_lines[pos : pos + len(expected_old)] == expected_old:
                            matched_at = pos
                            break
                if matched_at is None:
                    return BatchEditResult(
                        ok=False,
                        applied_files=[],
                        backup_ids={},
                        message=f"Hunk #{hunk_idx} failed to match in '{rel_path}' near line {old_start}. Zero files modified.",
                    )

                out_lines.extend(src_lines[cursor:matched_at])
                pos_cur = matched_at
                for hline in hunk_body:
                    if hline == "":
                        out_lines.append("")
                        pos_cur += 1
                    elif hline.startswith(" "):
                        out_lines.append(hline[1:])
                        pos_cur += 1
                    elif hline.startswith("-"):
                        pos_cur += 1
                    elif hline.startswith("+"):
                        out_lines.append(hline[1:])
                    else:
                        return BatchEditResult(
                            ok=False,
                            applied_files=[],
                            backup_ids={},
                            message=f"Invalid hunk line prefix in '{rel_path}': {hline[:40]}",
                        )
                cursor = pos_cur

            out_lines.extend(src_lines[cursor:])
            staged_buffers[target] = "\n".join(out_lines) + ("\n" if out_lines else "")
            if target not in ordered_targets:
                ordered_targets.append(target)

        # Phase 2: Backup & write all files
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        backup_ids: dict[str, str] = {}
        for target in ordered_targets:
            rel = str(target.relative_to(self.workspace_root)).replace("\\", "/")
            backup_id = f"bak_{uuid.uuid4().hex[:10]}"
            if original_buffers[target] is not None:
                bpath: Path | None = self.backup_dir / f"{backup_id}_{target.name}"
                shutil.copy2(target, bpath)
            else:
                bpath = None
            self._backup_index[backup_id] = (target, bpath)
            backup_ids[rel] = backup_id

        def _restore_all() -> None:
            for tgt, orig in original_buffers.items():
                if orig is None:
                    if tgt.is_file():
                        tgt.unlink()
                else:
                    tgt.write_text(orig, encoding="utf-8")

        try:
            for target in ordered_targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(staged_buffers[target], encoding="utf-8")
        except Exception as exc:
            _restore_all()
            return BatchEditResult(
                ok=False,
                applied_files=[],
                backup_ids=backup_ids,
                rolled_back=True,
                message=f"Patch write error ({exc}); atomically rolled back all files.",
            )

        # Phase 3: Cross-file syntax diagnostics -> atomic rollback if broken
        all_diags: list[DiagnosticIssue] = []
        for target in ordered_targets:
            all_diags.extend(self._run_diagnostics(target))

        rel_files = [str(t.relative_to(self.workspace_root)).replace("\\", "/") for t in ordered_targets]
        if fail_on_syntax_error and all_diags:
            _restore_all()
            return BatchEditResult(
                ok=False,
                applied_files=[],
                backup_ids=backup_ids,
                rolled_back=True,
                diagnostics=all_diags,
                message=(
                    f"Unified diff ROLLED BACK across {len(rel_files)} file(s) ({', '.join(rel_files)}) "
                    f"due to syntax diagnostics:\n{format_diagnostics(all_diags)}"
                ),
            )

        sem_warnings = self._run_semantic_lint(ordered_targets) if not all_diags else []
        msg = f"Applied unified diff atomically across {len(rel_files)} file(s): {', '.join(rel_files)}."
        if all_diags:
            msg = f"{msg}\n{format_diagnostics(all_diags)}"
        if sem_warnings:
            msg = f"{msg}\n" + "\n".join(sem_warnings)
        return BatchEditResult(
            ok=True,
            applied_files=rel_files,
            backup_ids=backup_ids,
            rolled_back=False,
            diagnostics=all_diags,
            semantic_warnings=sem_warnings,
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

    def _run_semantic_lint(self, targets: list[Path], *, max_items: int = 8) -> list[str]:
        """Run fast non-blocking post-edit semantic diagnostics (Python AST, optional javac/LSP)."""
        if not self.enable_semantic_lint and self.lsp_client is None:
            return []
        collected: list[SemanticDiagnostic] = []
        engine: StaticDiagnosticsEngine | None = None
        for target in targets:
            if not target.is_file():
                continue
            suffix = target.suffix.lower()
            if self.enable_semantic_lint:
                if suffix == ".py":
                    collected.extend(StaticDiagnosticsEngine.lint_python_semantics(target))
                elif suffix == ".java" and self.semantic_lint_javac:
                    if engine is None:
                        engine = StaticDiagnosticsEngine(self.workspace_root)
                    rep = engine.diagnose_file(target)
                    collected.extend(rep.diagnostics)
            if self.lsp_client is not None:
                try:
                    collected.extend(self.lsp_client.diagnose_file(target))
                except Exception:
                    pass
        lines: list[str] = []
        for d in collected[:max_items]:
            try:
                rel = str(Path(d.file_path).resolve().relative_to(self.workspace_root)).replace("\\", "/")
            except ValueError:
                rel = d.file_path
            code_part = f" [{d.code}]" if d.code else ""
            lines.append(f"[SEMANTIC LINT ADVISORY] {rel}:{d.line} ({d.severity}{code_part}) {d.message}")
        if len(collected) > max_items:
            lines.append(f"[SEMANTIC LINT ADVISORY] ... and {len(collected) - max_items} more diagnostic(s)")
        return lines
