from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from patchcraft.codebase.symbol_reader import SymbolContextReader
from patchcraft.codebase.test_selector import AffectedTestSelector
from patchcraft.guards.patch_security import FindingSeverity, PatchSecurityScanner

ReviewSeverity = Literal["BLOCK", "WARN", "INFO"]

_HUNK_NEW_LINE_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")
_TEST_FILE_RE = re.compile(r"(?:^|/)(?:tests?/|test_[^/]+\.py$|[^/]+_test\.(?:py|go|ts|tsx)$|[^/]+Test\.java$)", re.IGNORECASE)
_ASSERTION_RE = re.compile(r"\b(assert|assertThat|assertEquals|assertThrows|pytest\.raises|expect\s*\()\b")
_TEST_SKIP_RE = re.compile(r"(@pytest\.mark\.skip|pytest\.skip\s*\(|@Disabled\b|@Ignore\b|\bxit\s*\(|\bxdescribe\s*\()")
_EMPTY_CATCH_RE = re.compile(r"\bcatch\s*\([^)]*\)\s*\{\s*\}")
_BARE_EXCEPT_RE = re.compile(r"^\s*except(?:\s+[A-Za-z0-9_., ()]+)?:\s*$")
_PASS_ONLY_RE = re.compile(r"^\s*(pass|\.\.\.)\s*(?:#.*)?$")


class ReviewFinding(BaseModel):
    rule_id: str
    severity: ReviewSeverity
    file_path: str
    line_hint: int | None = None
    message: str
    suggestion: str = ""


class PatchReviewReport(BaseModel):
    verdict: Literal["APPROVE", "WARN", "BLOCK"] = "APPROVE"
    score: int = 100
    changed_files: list[str] = Field(default_factory=list)
    touched_symbols: list[str] = Field(default_factory=list)
    insertions: int = 0
    deletions: int = 0
    findings: list[ReviewFinding] = Field(default_factory=list)
    recommended_verify_cmd: str = ""

    def format_text(self) -> str:
        lines = [
            f"[PATCH SELF-REVIEW: {self.verdict} | score={self.score}/100]",
            f"  Files ({len(self.changed_files)}) : {', '.join(self.changed_files) or '(none)'}",
            f"  Churn      : +{self.insertions} / -{self.deletions} lines",
        ]
        if self.touched_symbols:
            lines.append(f"  AST Symbols: {', '.join(self.touched_symbols[:10])}")
        if self.recommended_verify_cmd:
            lines.append(f"  Verify Cmd : {self.recommended_verify_cmd}")
        if not self.findings:
            lines.append("  Findings   : None (clean semantic & security review)")
        else:
            lines.append(f"  Findings ({len(self.findings)}):")
            for f in self.findings:
                loc = f"{f.file_path}:{f.line_hint}" if f.line_hint else f.file_path
                lines.append(f"    - [{f.severity}] ({f.rule_id}) {loc}: {f.message}")
                if f.suggestion:
                    lines.append(f"      -> {f.suggestion}")
        return "\n".join(lines)


class SemanticPatchReviewer:
    """AST-aware pre-submission semantic reviewer catching common Coding Agent failure modes.

    Inspects a unified diff (+ optional live workspace for Tree-sitter symbol attribution and
    affected-test command selection) for:
      1. Diff-incremental security defects (delegating to PatchSecurityScanner -> BLOCK on CRITICAL/HIGH)
      2. Test weakening / assertion deletion / @Disabled / pytest.skip injection
      3. Newly introduced swallowed exceptions (`except: pass` / empty `catch (...) {}`)
      4. Disproportionate deletion / scope creep churn warnings
    """

    def __init__(self, *, max_recommended_churn: int = 250) -> None:
        self.max_recommended_churn = max(50, max_recommended_churn)
        self._security = PatchSecurityScanner()

    def review_diff(
        self,
        diff_text: str,
        *,
        repo_root: Path | str | None = None,
        disallow_test_edits: bool = True,
    ) -> PatchReviewReport:
        if not diff_text or not diff_text.strip():
            return PatchReviewReport(
                verdict="WARN",
                score=80,
                findings=[
                    ReviewFinding(
                        rule_id="empty_patch",
                        severity="WARN",
                        file_path="<workspace>",
                        message="Unified diff is empty; no tracked modifications detected.",
                        suggestion="Verify edits were applied and new files are tracked before submission.",
                    )
                ],
            )

        changed_files: list[str] = []
        file_added: dict[str, list[tuple[int, str]]] = {}
        file_removed: dict[str, list[tuple[int, str]]] = {}
        current_file: str | None = None
        new_line_no = 0
        insertions = 0
        deletions = 0

        for raw in diff_text.splitlines():
            if raw.startswith("+++ "):
                hdr = raw[4:].strip().split("\t", 1)[0]
                if hdr == "/dev/null":
                    current_file = None
                    continue
                current_file = hdr[2:] if hdr.startswith("b/") else hdr
                if current_file not in changed_files:
                    changed_files.append(current_file)
                    file_added[current_file] = []
                    file_removed[current_file] = []
                continue
            if raw.startswith("--- ") or raw.startswith("diff --git "):
                continue
            hm = _HUNK_NEW_LINE_RE.match(raw)
            if hm:
                new_line_no = int(hm.group(1))
                continue
            if current_file is None:
                continue
            if raw.startswith("+") and not raw.startswith("+++"):
                insertions += 1
                file_added[current_file].append((new_line_no, raw[1:]))
                new_line_no += 1
            elif raw.startswith("-") and not raw.startswith("---"):
                deletions += 1
                file_removed[current_file].append((new_line_no, raw[1:]))
            elif raw.startswith(" ") or raw == "":
                new_line_no += 1

        findings: list[ReviewFinding] = []

        # 1. Security scan on added lines
        sec_report = self._security.scan_diff(diff_text)
        for sf in sec_report.findings:
            sev: ReviewSeverity = (
                "BLOCK" if sf.severity in (FindingSeverity.CRITICAL, FindingSeverity.HIGH) else "WARN"
            )
            findings.append(
                ReviewFinding(
                    rule_id=f"security:{sf.rule_id}",
                    severity=sev,
                    file_path=sf.file_path,
                    line_hint=sf.line_number,
                    message=sf.message,
                    suggestion="Remove hardcoded secret or unsafe sink before submitting.",
                )
            )

        # 2. Per-file semantic checks (test weakening & swallowed exceptions)
        for rel in changed_files:
            added = file_added.get(rel, [])
            removed = file_removed.get(rel, [])
            is_test = bool(_TEST_FILE_RE.search(rel))

            if is_test:
                removed_asserts = sum(1 for _, txt in removed if _ASSERTION_RE.search(txt))
                added_asserts = sum(1 for _, txt in added if _ASSERTION_RE.search(txt))
                skipped_tests = [(ln, txt) for ln, txt in added if _TEST_SKIP_RE.search(txt)]
                if skipped_tests:
                    findings.append(
                        ReviewFinding(
                            rule_id="test_skipped",
                            severity="BLOCK",
                            file_path=rel,
                            line_hint=skipped_tests[0][0],
                            message="Patch introduces skipped/disabled test annotation instead of fixing root cause.",
                            suggestion="Remove skip/@Disabled and fix the underlying production code.",
                        )
                    )
                elif removed_asserts > added_asserts:
                    findings.append(
                        ReviewFinding(
                            rule_id="test_assertion_weakened",
                            severity="BLOCK" if disallow_test_edits else "WARN",
                            file_path=rel,
                            line_hint=removed[0][0] if removed else None,
                            message=f"Removed {removed_asserts} test assertion(s) while adding only {added_asserts}.",
                            suggestion="Preserve existing test assertions and fix production logic instead.",
                        )
                    )
                elif disallow_test_edits:
                    findings.append(
                        ReviewFinding(
                            rule_id="test_file_modified",
                            severity="WARN",
                            file_path=rel,
                            line_hint=added[0][0] if added else None,
                            message="Test file modified while holdout test-tampering policy is active.",
                            suggestion="Ensure edits to tests are strictly requested by the task.",
                        )
                    )

            # Swallowed exceptions in added lines
            for idx_a, (ln, txt) in enumerate(added):
                if _EMPTY_CATCH_RE.search(txt):
                    findings.append(
                        ReviewFinding(
                            rule_id="swallowed_exception",
                            severity="WARN",
                            file_path=rel,
                            line_hint=ln,
                            message="Empty catch block silently swallows exceptions.",
                            suggestion="Log, handle explicitly, or rethrow the exception.",
                        )
                    )
                if _BARE_EXCEPT_RE.match(txt) and idx_a + 1 < len(added):
                    next_ln, next_txt = added[idx_a + 1]
                    if next_ln == ln + 1 and _PASS_ONLY_RE.match(next_txt):
                        findings.append(
                            ReviewFinding(
                                rule_id="swallowed_exception",
                                severity="WARN",
                                file_path=rel,
                                line_hint=ln,
                                message="Silent `except: pass` block introduced in patch.",
                                suggestion="Handle the specific exception or propagate an informative error.",
                            )
                        )

        # 3. Excessive churn / scope creep heuristic
        total_churn = insertions + deletions
        if total_churn > self.max_recommended_churn:
            findings.append(
                ReviewFinding(
                    rule_id="excessive_churn",
                    severity="WARN",
                    file_path="<patch>",
                    message=f"Large diff churn ({total_churn} lines > {self.max_recommended_churn}); risk of unintended scope creep.",
                    suggestion="Keep patches minimal and surgical to the root cause.",
                )
            )
        elif deletions > max(40, insertions * 3):
            findings.append(
                ReviewFinding(
                    rule_id="heavy_deletion",
                    severity="WARN",
                    file_path="<patch>",
                    message=f"Patch deletes {deletions} lines while adding only {insertions}; verify no functionality was dropped.",
                    suggestion="Inspect git diff carefully before final submission.",
                )
            )

        # 4. Tree-sitter AST symbol attribution & minimal targeted test recommendation
        touched_symbols: list[str] = []
        recommended_verify_cmd = ""
        if repo_root is not None:
            root = Path(repo_root).resolve()
            for rel in changed_files:
                fpath = (root / rel).resolve()
                try:
                    fpath.relative_to(root)
                except ValueError:
                    continue
                if not fpath.is_file():
                    continue
                lang = {
                    ".py": "python",
                    ".java": "java",
                    ".ts": "typescript",
                    ".tsx": "tsx",
                    ".go": "go",
                }.get(fpath.suffix.lower())
                if not lang:
                    continue
                outline = SymbolContextReader._extract_outline(rel, fpath.read_text(encoding="utf-8", errors="replace"), lang)
                if outline is None:
                    continue
                touched_lines = {ln for ln, _ in file_added.get(rel, [])} | {ln for ln, _ in file_removed.get(rel, [])}
                for sym in outline.symbols:
                    end_ln = sym.end_line or (sym.line + 25)
                    if any(sym.line <= ln <= end_ln for ln in touched_lines):
                        qname = f"{sym.parent}.{sym.name}" if sym.parent else sym.name
                        tag = f"{rel}::{qname}"
                        if tag not in touched_symbols:
                            touched_symbols.append(tag)
            try:
                sel = AffectedTestSelector(root).select(changed_files)
                recommended_verify_cmd = sel.recommended_command
            except Exception:
                recommended_verify_cmd = ""

        block_cnt = sum(1 for f in findings if f.severity == "BLOCK")
        warn_cnt = sum(1 for f in findings if f.severity == "WARN")
        score = max(0, 100 - block_cnt * 30 - warn_cnt * 10)
        verdict: Literal["APPROVE", "WARN", "BLOCK"] = (
            "BLOCK" if block_cnt > 0 else ("WARN" if warn_cnt > 0 else "APPROVE")
        )
        return PatchReviewReport(
            verdict=verdict,
            score=score,
            changed_files=changed_files,
            touched_symbols=touched_symbols,
            insertions=insertions,
            deletions=deletions,
            findings=findings,
            recommended_verify_cmd=recommended_verify_cmd,
        )
