from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.codebase.treesitter_extractor import extract_with_treesitter
from patchcraft.eval.trajectory import TrajectoryReport
from patchcraft.eval.verifier import PatchVerificationResult, parse_diff_stats
from patchcraft.guards.patch_security import PatchSecurityReport, PatchSecurityScanner

_HUNK_LINE_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@(?:\s+(.*))?$")
_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_DIFF_SYM_PATTERNS = (
    re.compile(r"^[ +]\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\("),
    re.compile(r"^[ +]\s*(?:export\s+)?(?:class|interface|enum|record)\s+([A-Za-z_]\w*)"),
    re.compile(r"^[ +]\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\("),
    re.compile(
        r"^[ +]\s*(?:public|protected|private)\s+(?:static\s+)?(?:final\s+|synchronized\s+)*"
        r"(?:<[^>]+>\s+)?[\w.<>\[\], ?]+\s+([a-zA-Z_]\w*)\s*\("
    ),
)


class ChangedFileSummary(BaseModel):
    rel_path: str
    added_lines: int = 0
    deleted_lines: int = 0
    impacted_symbols: list[str] = Field(default_factory=list)


class PrSummaryReport(BaseModel):
    """Structured GitHub PR / Issue resolution summary combining diff, AST symbols, verification, and telemetry."""

    title: str
    files: list[ChangedFileSummary] = Field(default_factory=list)
    total_added: int = 0
    total_deleted: int = 0
    total_churn: int = 0
    verification_passed: bool | None = None
    verification_command: str = ""
    steps_used: int | None = None
    cache_hit_pct: float | None = None
    cost_usd: float | None = None
    security_report: PatchSecurityReport | None = None

    def render_markdown(self) -> str:
        lines = [
            f"## {self.title}",
            "",
            "### Summary of Changes",
            f"- **Modified Files**: `{len(self.files)}` | **Diff Churn**: `+{self.total_added} / -{self.total_deleted}` (`{self.total_churn}` lines)",
        ]
        if self.security_report is not None:
            sec_badge = "CLEAN (0 findings)" if self.security_report.clean else f"{len(self.security_report.findings)} finding(s)"
            lines.append(f"- **Diff Security Scan**: `{sec_badge}`")
        if self.verification_passed is not None:
            badge = "PASS" if self.verification_passed else "FAIL"
            cmd_note = f" (`{self.verification_command}`)" if self.verification_command else ""
            lines.append(f"- **Holdout Verification**: `{badge}`{cmd_note}")
        if self.steps_used is not None:
            cache_str = f"{self.cache_hit_pct:.1f}%" if self.cache_hit_pct is not None else "n/a"
            cost_str = f"${self.cost_usd:.5f}" if self.cost_usd is not None else "n/a"
            lines.append(
                f"- **Agent Telemetry**: `{self.steps_used}` steps | KV-Cache Hit `{cache_str}` | Cost `{cost_str}`"
            )

        if self.files:
            lines.extend(
                [
                    "",
                    "| File | Churn | AST Symbols Touched |",
                    "| :--- | :---: | :--- |",
                ]
            )
            for f in self.files:
                syms = ", ".join(f"`{s}`" for s in f.impacted_symbols[:5]) if f.impacted_symbols else "_module-level_"
                lines.append(f"| `{f.rel_path}` | `+{f.added_lines}/-{f.deleted_lines}` | {syms} |")

        lines.extend(["", "_Generated automatically by PatchCraft (`patchcraft pr-summary`)._"])
        return "\n".join(lines)


class PrReportGenerator:
    """Combines unified diff hunks, Tree-sitter AST symbol ranges, verification results, and trajectory telemetry."""

    @staticmethod
    def _parse_per_file_hunks(patch_text: str) -> dict[str, tuple[int, int, list[tuple[int, int]], list[str]]]:
        stats: dict[str, tuple[int, int, list[tuple[int, int]], list[str]]] = {}
        current_file: str | None = None
        added = 0
        deleted = 0
        ranges: list[tuple[int, int]] = []
        diff_syms: list[str] = []

        def _flush() -> None:
            if current_file is not None:
                stats[current_file] = (added, deleted, list(ranges), list(diff_syms))

        for line in patch_text.splitlines():
            fm = _DIFF_FILE_RE.match(line)
            if fm:
                _flush()
                current_file = fm.group(2).strip()
                added = 0
                deleted = 0
                ranges = []
                diff_syms = []
                continue
            if current_file is None:
                continue
            hm = _HUNK_LINE_RE.match(line)
            if hm:
                start = int(hm.group(1))
                length = int(hm.group(2)) if hm.group(2) is not None else 1
                ranges.append((start, start + max(1, length) - 1))
                continue
            if line.startswith("+++ ") or line.startswith("--- "):
                continue
            for pat in _DIFF_SYM_PATTERNS:
                sm = pat.match(line)
                if sm:
                    name = sm.group(1)
                    if name not in ("if", "for", "while", "switch", "catch") and name not in diff_syms:
                        diff_syms.append(name)
                    break
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                deleted += 1
        _flush()
        return stats

    @staticmethod
    def _find_symbols_for_ranges(repo_root: Path | None, rel_path: str, ranges: list[tuple[int, int]]) -> list[str]:
        if repo_root is None or not ranges:
            return []
        target = (repo_root / rel_path).resolve()
        if not target.is_file():
            return []
        suffix = target.suffix.lower()
        lang_map = {".py": "python", ".java": "java", ".ts": "typescript", ".tsx": "tsx"}
        lang = lang_map.get(suffix)
        if not lang:
            return []
        source = target.read_text(encoding="utf-8", errors="replace")
        outline = extract_with_treesitter(rel_path, source, lang)
        if outline is None or not outline.symbols:
            return []

        ordered = sorted(outline.symbols, key=lambda s: s.line)
        touched_syms: list[str] = []
        for start, end in ranges:
            # Attribute each hunk to the nearest symbol defined at or before the hunk end (or inside the hunk)
            best_before: str | None = None
            for sym in ordered:
                label = f"{sym.parent}.{sym.name}" if sym.parent else sym.name
                if start <= sym.line <= end:
                    if label not in touched_syms:
                        touched_syms.append(label)
                elif sym.line <= start:
                    best_before = label
            if best_before and best_before not in touched_syms:
                touched_syms.append(best_before)
        return touched_syms

    def generate(
        self,
        patch_text: str,
        *,
        title: str = "PatchCraft Automated Fix",
        repo_root: Path | str | None = None,
        verification: PatchVerificationResult | None = None,
        verify_command: str = "",
        trajectory: TrajectoryReport | None = None,
    ) -> PrSummaryReport:
        root_path = Path(repo_root).resolve() if repo_root is not None else None
        touched, total_added, total_deleted = parse_diff_stats(patch_text)
        per_file = self._parse_per_file_hunks(patch_text)

        file_summaries: list[ChangedFileSummary] = []
        for rel in touched:
            add_n, del_n, ranges, diff_syms = per_file.get(rel, (0, 0, [], []))
            syms = self._find_symbols_for_ranges(root_path, rel, ranges) or diff_syms
            file_summaries.append(
                ChangedFileSummary(
                    rel_path=rel,
                    added_lines=add_n,
                    deleted_lines=del_n,
                    impacted_symbols=syms,
                )
            )

        return PrSummaryReport(
            title=title,
            files=file_summaries,
            total_added=total_added,
            total_deleted=total_deleted,
            total_churn=total_added + total_deleted,
            verification_passed=verification.resolved if verification is not None else None,
            verification_command=verify_command,
            steps_used=trajectory.total_steps if trajectory is not None else None,
            cache_hit_pct=trajectory.overall_cache_hit_pct if trajectory is not None else None,
            cost_usd=trajectory.cost_usd if trajectory is not None else None,
            security_report=PatchSecurityScanner().scan_diff(patch_text),
        )
