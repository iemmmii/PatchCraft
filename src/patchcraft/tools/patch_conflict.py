from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+?)(?:\t.*)?$")
_HUNK_HDR_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


class HunkRange(BaseModel):
    file_path: str
    old_start: int
    old_end: int
    new_start: int
    new_end: int


class HunkOverlap(BaseModel):
    file_path: str
    patch_a_range: str
    patch_b_range: str
    overlap_lines: int
    severity: str = "CONFLICT"


class PatchConflictReport(BaseModel):
    patch_a_files: list[str] = Field(default_factory=list)
    patch_b_files: list[str] = Field(default_factory=list)
    shared_files: list[str] = Field(default_factory=list)
    overlaps: list[HunkOverlap] = Field(default_factory=list)
    has_conflicts: bool = False
    clean_git_compose_ok: bool | None = None
    compose_error: str = ""

    def render_markdown(self) -> str:
        verdict = "CONFLICT" if self.has_conflicts else "CLEAN"
        lines = [
            f"## PatchCraft Multi-Patch Conflict Analysis — **{verdict}**",
            (
                f"- **Patch A Files**: `{len(self.patch_a_files)}` | **Patch B Files**: `{len(self.patch_b_files)}` | "
                f"**Shared Files**: `{len(self.shared_files)}` | **Overlapping Hunks**: `{len(self.overlaps)}`"
            ),
        ]
        if self.clean_git_compose_ok is not None:
            lines.append(f"- **3-Way Compose Check (`git apply --check`)**: `{'PASS' if self.clean_git_compose_ok else 'FAIL'}`")
            if self.compose_error:
                lines.append(f"  - Detail: `{self.compose_error}`")
        if self.overlaps:
            lines.extend(["", "| File | Patch A Lines | Patch B Lines | Overlap | Severity |", "| :--- | :---: | :---: | :---: | :---: |"])
            for ov in self.overlaps:
                lines.append(
                    f"| `{ov.file_path}` | `{ov.patch_a_range}` | `{ov.patch_b_range}` | `{ov.overlap_lines}` | `{ov.severity}` |"
                )
        return "\n".join(lines)


class PatchConflictAnalyzer:
    """Detects overlapping unified-diff hunks across parallel candidate patches (e.g., Best-of-N
    or multi-agent workers) and optionally verifies clean sequential composability via git apply."""

    @staticmethod
    def parse_hunks(diff_text: str) -> list[HunkRange]:
        hunks: list[HunkRange] = []
        current_file: str | None = None
        for line in diff_text.splitlines():
            if line.startswith("+++ "):
                m = _DIFF_FILE_RE.match(line)
                if m:
                    raw = m.group(1).strip()
                    current_file = None if raw == "/dev/null" else raw.lstrip("./")
                continue
            if line.startswith("@@ ") and current_file:
                hm = _HUNK_HDR_RE.match(line)
                if hm:
                    os_line = int(hm.group(1))
                    o_cnt = int(hm.group(2)) if hm.group(2) is not None else 1
                    ns_line = int(hm.group(3))
                    n_cnt = int(hm.group(4)) if hm.group(4) is not None else 1
                    o_end = os_line + max(1, o_cnt) - 1
                    n_end = ns_line + max(1, n_cnt) - 1
                    hunks.append(
                        HunkRange(
                            file_path=current_file,
                            old_start=os_line,
                            old_end=o_end,
                            new_start=ns_line,
                            new_end=n_end,
                        )
                    )
        return hunks

    def analyze(
        self,
        patch_a: str,
        patch_b: str,
        *,
        repo_root: Path | str | None = None,
        proximity_lines: int = 0,
    ) -> PatchConflictReport:
        hunks_a = self.parse_hunks(patch_a)
        hunks_b = self.parse_hunks(patch_b)
        files_a = sorted({h.file_path for h in hunks_a})
        files_b = sorted({h.file_path for h in hunks_b})
        shared = sorted(set(files_a) & set(files_b))
        margin = max(0, int(proximity_lines))

        overlaps: list[HunkOverlap] = []
        for ha in hunks_a:
            for hb in hunks_b:
                if ha.file_path != hb.file_path:
                    continue
                lo = max(ha.old_start, hb.old_start)
                hi = min(ha.old_end, hb.old_end)
                if lo <= hi:
                    overlaps.append(
                        HunkOverlap(
                            file_path=ha.file_path,
                            patch_a_range=f"L{ha.old_start}-L{ha.old_end}",
                            patch_b_range=f"L{hb.old_start}-L{hb.old_end}",
                            overlap_lines=hi - lo + 1,
                            severity="CONFLICT",
                        )
                    )
                elif margin > 0 and min(abs(ha.old_end - hb.old_start), abs(hb.old_end - ha.old_start)) <= margin:
                    overlaps.append(
                        HunkOverlap(
                            file_path=ha.file_path,
                            patch_a_range=f"L{ha.old_start}-L{ha.old_end}",
                            patch_b_range=f"L{hb.old_start}-L{hb.old_end}",
                            overlap_lines=0,
                            severity="ADJACENT_WARN",
                        )
                    )

        compose_ok: bool | None = None
        compose_err = ""
        if repo_root is not None:
            compose_ok, compose_err = self._check_git_compose(Path(repo_root).resolve(), patch_a, patch_b)

        has_real_conflict = any(o.severity == "CONFLICT" for o in overlaps) or (compose_ok is False)
        return PatchConflictReport(
            patch_a_files=files_a,
            patch_b_files=files_b,
            shared_files=shared,
            overlaps=overlaps,
            has_conflicts=has_real_conflict,
            clean_git_compose_ok=compose_ok,
            compose_error=compose_err,
        )

    @staticmethod
    def _check_git_compose(repo_root: Path, patch_a: str, patch_b: str) -> tuple[bool, str]:
        if not (repo_root / ".git").exists():
            return False, "Repository is not a git repo"
        with tempfile.TemporaryDirectory(prefix="pc_conflict_chk_") as tmp_dir:
            tmp = Path(tmp_dir)
            wt_dir = tmp / "wt"
            pa = tmp / "a.patch"
            pb = tmp / "b.patch"
            pa.write_text(patch_a, encoding="utf-8")
            pb.write_text(patch_b, encoding="utf-8")
            add_res = subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if add_res.returncode != 0:
                return False, add_res.stderr.strip() or "Failed to create detached worktree"
            try:
                r1 = subprocess.run(
                    ["git", "apply", str(pa)],
                    cwd=str(wt_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                if r1.returncode != 0:
                    return False, f"Patch A failed to apply: {r1.stderr.strip()}"
                r2 = subprocess.run(
                    ["git", "apply", "--check", str(pb)],
                    cwd=str(wt_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                if r2.returncode != 0:
                    return False, f"Patch B conflicts after Patch A: {r2.stderr.strip()}"
                return True, ""
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt_dir)],
                    cwd=str(repo_root),
                    capture_output=True,
                    check=False,
                )
