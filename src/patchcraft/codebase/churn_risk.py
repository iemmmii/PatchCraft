from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.codebase.repo_map import (
    DEFAULT_IGNORE_DIRS,
    extract_go_outline,
    extract_java_outline,
    extract_python_outline,
)
from patchcraft.codebase.treesitter_extractor import extract_with_treesitter

_FIX_MSG_RE = re.compile(r"\b(fix|bug|hotfix|revert|race|crash|leak|vuln|cve|patch|broken)\b", re.IGNORECASE)
_EXT_TO_LANG = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
}


class FileChurnRisk(BaseModel):
    rel_path: str
    commits: int = 0
    fix_commits: int = 0
    lines_added: int = 0
    lines_deleted: int = 0
    symbol_count: int = 0
    risk_score: float = 0.0
    risk_level: str = "LOW"


class RepoChurnReport(BaseModel):
    repo_root: str
    window_days: int
    commits_analyzed: int = 0
    hotspots: list[FileChurnRisk] = Field(default_factory=list)

    def format_text(self, top_n: int = 12) -> str:
        lines = [
            f"[GIT CHURN RISK PROFILE] (window={self.window_days}d, commits={self.commits_analyzed}, files={len(self.hotspots)})",
        ]
        if not self.hotspots:
            lines.append("  (no git commit history found in window)")
            return "\n".join(lines)
        for h in self.hotspots[:top_n]:
            lines.append(
                f"  - [{h.risk_level}] {h.rel_path} | score={h.risk_score:.1f} | "
                f"commits={h.commits} (fix={h.fix_commits}) | churn=+{h.lines_added}/-{h.lines_deleted} | symbols={h.symbol_count}"
            )
        return "\n".join(lines)

    def render_markdown(self, top_n: int = 15) -> str:
        lines = [
            "## PatchCraft Git Churn & Bugspot Risk Report",
            f"- **Window**: `{self.window_days}` days | **Commits Analyzed**: `{self.commits_analyzed}` | **Tracked Hotspots**: `{len(self.hotspots)}`",
            "",
            "| File | Risk | Score | Commits | Fix Commits | Churn (+/-) | AST Symbols |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for h in self.hotspots[:top_n]:
            lines.append(
                f"| `{h.rel_path}` | `{h.risk_level}` | `{h.risk_score:.1f}` | `{h.commits}` | "
                f"`{h.fix_commits}` | `+{h.lines_added}/-{h.lines_deleted}` | `{h.symbol_count}` |"
            )
        return "\n".join(lines)


class GitChurnRiskAnalyzer:
    """Combines Git commit frequency, bug-fix commit density, line churn, and Tree-sitter AST
    symbol complexity into a Bugspots-style composite risk score for each repository file."""

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()

    @staticmethod
    def _count_ast_symbols(full_path: Path, rel_path: str) -> int:
        lang = _EXT_TO_LANG.get(full_path.suffix.lower())
        if not lang or not full_path.is_file():
            return 0
        try:
            src = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return 0
        outline = None
        if lang in ("python", "java", "typescript", "tsx"):
            outline = extract_with_treesitter(rel_path, src, lang)
        if outline is None:
            if lang == "python":
                outline = extract_python_outline(rel_path, src)
            elif lang == "java":
                outline = extract_java_outline(rel_path, src)
            elif lang == "go":
                outline = extract_go_outline(rel_path, src)
        return len(outline.symbols) if outline is not None else 0

    @staticmethod
    def _is_ignored(rel_path: str) -> bool:
        parts = rel_path.replace("\\", "/").split("/")
        return any(p in DEFAULT_IGNORE_DIRS for p in parts)

    def analyze(self, *, days: int = 90, top_n: int = 20, max_commits: int = 500) -> RepoChurnReport:
        window = max(1, min(3650, int(days)))
        cap = max(1, min(2000, int(max_commits)))
        if not (self.repo_root / ".git").exists():
            return RepoChurnReport(repo_root=str(self.repo_root), window_days=window)

        cmd = [
            "git",
            "log",
            f"--since={window}.days.ago",
            f"-n{cap}",
            "--numstat",
            "--format=COMMIT|%s",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return RepoChurnReport(repo_root=str(self.repo_root), window_days=window)

        commits_by_file: dict[str, int] = defaultdict(int)
        fixes_by_file: dict[str, int] = defaultdict(int)
        added_by_file: dict[str, int] = defaultdict(int)
        deleted_by_file: dict[str, int] = defaultdict(int)
        commits_analyzed = 0
        current_is_fix = False
        seen_in_commit: set[str] = set()

        for line in proc.stdout.splitlines():
            if line.startswith("COMMIT|"):
                commits_analyzed += 1
                subject = line.removeprefix("COMMIT|")
                current_is_fix = bool(_FIX_MSG_RE.search(subject))
                seen_in_commit = set()
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            add_s, del_s, raw_path = parts
            norm_path = raw_path.strip().replace("\\", "/")
            if not norm_path or self._is_ignored(norm_path):
                continue
            full_p = self.repo_root / norm_path
            if not full_p.is_file():
                continue
            if norm_path not in seen_in_commit:
                commits_by_file[norm_path] += 1
                if current_is_fix:
                    fixes_by_file[norm_path] += 1
                seen_in_commit.add(norm_path)
            if add_s.isdigit():
                added_by_file[norm_path] += int(add_s)
            if del_s.isdigit():
                deleted_by_file[norm_path] += int(del_s)

        scored: list[FileChurnRisk] = []
        for rel_path, cnt in commits_by_file.items():
            fixes = fixes_by_file[rel_path]
            adds = added_by_file[rel_path]
            dels = deleted_by_file[rel_path]
            syms = self._count_ast_symbols(self.repo_root / rel_path, rel_path)
            churn_factor = min(30.0, (adds + dels) / 20.0)
            sym_factor = min(20.0, syms * 0.8)
            score = round(cnt * 6.0 + fixes * 14.0 + churn_factor + sym_factor, 2)
            if score >= 55.0:
                level = "HIGH"
            elif score >= 25.0:
                level = "MEDIUM"
            else:
                level = "LOW"
            scored.append(
                FileChurnRisk(
                    rel_path=rel_path,
                    commits=cnt,
                    fix_commits=fixes,
                    lines_added=adds,
                    lines_deleted=dels,
                    symbol_count=syms,
                    risk_score=score,
                    risk_level=level,
                )
            )

        scored.sort(key=lambda x: (-x.risk_score, -x.fix_commits, x.rel_path))
        return RepoChurnReport(
            repo_root=str(self.repo_root),
            window_days=window,
            commits_analyzed=commits_analyzed,
            hotspots=scored[: max(1, int(top_n))],
        )
