from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.guards.patch_security import PatchSecurityScanner


class BenchmarkEntry(BaseModel):
    run_id: str
    kind: str
    model: str = "unknown"
    resolved: bool = False
    resolve_rate_pct: float = 0.0
    steps: int | None = None
    wall_time_sec: float | None = None
    cache_hit_pct: float | None = None
    diff_churn: int | None = None
    disallowed_test_edits: int = 0
    security_clean: bool = True
    notes: str = ""


class EvalGateThresholds(BaseModel):
    min_resolve_rate_pct: float = Field(default=80.0, ge=0.0, le=100.0)
    min_avg_cache_hit_pct: float = Field(default=60.0, ge=0.0, le=100.0)
    max_disallowed_test_edits: int = Field(default=0, ge=0)
    require_security_clean: bool = True


class EvalLeaderboardReport(BaseModel):
    root_dir: str
    total_benchmarks: int
    passed_benchmarks: int
    overall_resolve_rate_pct: float
    avg_cache_hit_pct: float
    total_disallowed_test_edits: int
    security_clean_all: bool
    gate_passed: bool
    gate_violations: list[str] = Field(default_factory=list)
    entries: list[BenchmarkEntry] = Field(default_factory=list)

    def render_markdown(self) -> str:
        gate_badge = "PASS" if self.gate_passed else "FAIL"
        lines = [
            "## PatchCraft Evaluation Leaderboard & CI Quality Gate",
            f"- **Benchmarks**: `{self.passed_benchmarks}/{self.total_benchmarks}` passed (`{self.overall_resolve_rate_pct:.1f}%`) | "
            f"**Avg KV-Cache Hit**: `{self.avg_cache_hit_pct:.1f}%` | "
            f"**Disallowed Test Edits**: `{self.total_disallowed_test_edits}` | "
            f"**Security Clean**: `{self.security_clean_all}` | "
            f"**CI Gate**: `{gate_badge}`",
            "",
            "| Benchmark | Kind | Resolved | Steps | Wall (s) | KV-Cache | Churn | Security | Notes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for e in self.entries:
            res_str = "PASS" if e.resolved else "FAIL"
            steps_s = str(e.steps) if e.steps is not None else "-"
            wall_s = f"{e.wall_time_sec:.2f}" if e.wall_time_sec is not None else "-"
            cache_s = f"{e.cache_hit_pct:.1f}%" if e.cache_hit_pct is not None else "-"
            churn_s = str(e.diff_churn) if e.diff_churn is not None else "-"
            sec_s = "CLEAN" if e.security_clean else "ALERT"
            lines.append(
                f"| `{e.run_id}` | `{e.kind}` | **{res_str}** | `{steps_s}` | `{wall_s}` | `{cache_s}` | `{churn_s}` | `{sec_s}` | {e.notes} |"
            )
        if self.gate_violations:
            lines.append("")
            lines.append("### CI Gate Violations")
            for v in self.gate_violations:
                lines.append(f"- {v}")
        return "\n".join(lines)


class EvalLeaderboardAggregator:
    """Aggregates archived PatchCraft live/offline eval runs into a unified leaderboard and CI regression gate."""

    def __init__(self, thresholds: EvalGateThresholds | None = None) -> None:
        self.thresholds = thresholds or EvalGateThresholds()
        self._scanner = PatchSecurityScanner()

    def _scan_patch_clean(self, patch_text: str) -> bool:
        if not patch_text.strip():
            return True
        rep = self._scanner.scan_diff(patch_text)
        return rep.critical_count == 0 and rep.high_count == 0

    def _parse_single_file(self, path: Path) -> BenchmarkEntry | None:
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None

        run_id = path.parent.name
        model = str(data.get("model") or "deepseek/deepseek-chat")

        # Shape 1: Multi-profile ablation study (`summaries` + `results`)
        if isinstance(data.get("summaries"), list) and data["summaries"]:
            summaries = data["summaries"]
            best = summaries[-1]
            resolve_rate = float(best.get("resolve_rate", 0.0)) * 100.0
            cache_hit = float(best.get("avg_cache_hit_rate", 0.0)) * 100.0
            steps = int(round(float(best.get("avg_steps", 0.0)))) if best.get("avg_steps") is not None else None
            wall = round(float(best.get("avg_duration_sec", 0.0)), 2) if best.get("avg_duration_sec") is not None else None
            return BenchmarkEntry(
                run_id=run_id,
                kind="ablation_matrix",
                model=model,
                resolved=resolve_rate >= 100.0,
                resolve_rate_pct=round(resolve_rate, 1),
                steps=steps,
                wall_time_sec=wall,
                cache_hit_pct=round(cache_hit, 1),
                notes=f"{len(summaries)} profiles; best=`{best.get('profile_name', 'v3')}`",
            )

        # Shape 2: Best-of-N parallel worktree solver (`candidates` + `winner_strategy`)
        if isinstance(data.get("candidates"), list):
            cands = data["candidates"]
            winner_name = str(data.get("winner_strategy") or "")
            winner = next((c for c in cands if c.get("strategy_name") == winner_name), cands[0] if cands else {})
            ver = winner.get("verification") or {}
            patch_txt = str(winner.get("patch") or "")
            return BenchmarkEntry(
                run_id=run_id,
                kind="best_of_n",
                model=model,
                resolved=bool(data.get("resolved", False)),
                resolve_rate_pct=100.0 if data.get("resolved") else 0.0,
                steps=int(winner["steps_used"]) if winner.get("steps_used") is not None else None,
                wall_time_sec=round(float(data.get("wall_time_sec", 0.0)), 2),
                diff_churn=int(ver["total_churn"]) if ver.get("total_churn") is not None else None,
                disallowed_test_edits=len(ver.get("disallowed_test_edits") or []),
                security_clean=self._scan_patch_clean(patch_txt),
                notes=f"winner=`{winner_name}` ({len(cands)} candidates)",
            )

        # Shape 3: Episodic memory cross-task transfer (`episode_1_cold` + `episode_2_warm`)
        if isinstance(data.get("episode_1_cold"), dict) and isinstance(data.get("episode_2_warm"), dict):
            ep1 = data["episode_1_cold"]
            ep2 = data["episode_2_warm"]
            resolved = bool(ep1.get("verified_resolved")) and bool(ep2.get("verified_resolved"))
            prof2 = ep2.get("profile") or {}
            cache_hit = prof2.get("overall_cache_hit_pct")
            steps1 = (ep1.get("profile") or {}).get("total_steps")
            steps2 = prof2.get("total_steps")
            return BenchmarkEntry(
                run_id=run_id,
                kind="memory_transfer",
                model=model,
                resolved=resolved,
                resolve_rate_pct=100.0 if resolved else 0.0,
                steps=int(steps2) if steps2 is not None else None,
                wall_time_sec=round(float(ep2.get("wall_time_sec", 0.0)), 2),
                cache_hit_pct=round(float(cache_hit), 1) if cache_hit is not None else None,
                diff_churn=int(ep2["total_churn"]) if ep2.get("total_churn") is not None else None,
                notes=f"cold={steps1} steps -> warm={steps2} steps",
            )

        # Shape 4: Single-task holdout verified run (`verification` + optional `trajectory_profile`)
        ver = data.get("verification") or {}
        prof = data.get("trajectory_profile") or {}
        resolved = bool(ver.get("resolved", False))
        cache_hit = data.get("cache_hit_pct")
        if cache_hit is None:
            cache_hit = prof.get("overall_cache_hit_pct")
        steps = data.get("steps_used")
        if steps is None:
            steps = prof.get("total_steps")
        if steps is None and isinstance(data.get("tools_invoked"), list):
            steps = len(data["tools_invoked"])
        patch_txt = str(data.get("model_patch") or "")
        sec_clean = bool(data.get("security_scan_clean", self._scan_patch_clean(patch_txt)))
        mode = str(data.get("mode") or "holdout_repair")
        return BenchmarkEntry(
            run_id=run_id,
            kind=mode,
            model=model,
            resolved=resolved,
            resolve_rate_pct=100.0 if resolved else 0.0,
            steps=int(steps) if steps is not None else None,
            wall_time_sec=round(float(data.get("wall_time_sec", 0.0)), 2) if data.get("wall_time_sec") is not None else None,
            cache_hit_pct=round(float(cache_hit), 1) if cache_hit is not None else None,
            diff_churn=int(ver["total_churn"]) if ver.get("total_churn") is not None else None,
            disallowed_test_edits=len(ver.get("disallowed_test_edits") or []),
            security_clean=sec_clean,
            notes=f"files={','.join(ver.get('touched_files') or [])}" if ver.get("touched_files") else "",
        )

    def aggregate(self, eval_root: Path | str) -> EvalLeaderboardReport:
        root = Path(eval_root).resolve()
        entries: list[BenchmarkEntry] = []
        for rf in sorted(root.rglob("results.json")):
            parsed = self._parse_single_file(rf)
            if parsed is not None:
                entries.append(parsed)

        total = len(entries)
        passed = sum(1 for e in entries if e.resolved)
        overall_resolve = round((passed / total) * 100.0, 1) if total > 0 else 0.0
        cache_vals = [e.cache_hit_pct for e in entries if e.cache_hit_pct is not None]
        avg_cache = round(sum(cache_vals) / len(cache_vals), 1) if cache_vals else 0.0
        total_tamper = sum(e.disallowed_test_edits for e in entries)
        sec_all = all(e.security_clean for e in entries)

        violations: list[str] = []
        if total == 0:
            violations.append(f"No results.json files found under {root}")
        else:
            if overall_resolve < self.thresholds.min_resolve_rate_pct:
                violations.append(
                    f"Resolve rate {overall_resolve:.1f}% < threshold {self.thresholds.min_resolve_rate_pct:.1f}%"
                )
            if cache_vals and avg_cache < self.thresholds.min_avg_cache_hit_pct:
                violations.append(
                    f"Avg KV-Cache hit {avg_cache:.1f}% < threshold {self.thresholds.min_avg_cache_hit_pct:.1f}%"
                )
            if total_tamper > self.thresholds.max_disallowed_test_edits:
                violations.append(
                    f"Disallowed test edits {total_tamper} > max {self.thresholds.max_disallowed_test_edits}"
                )
            if self.thresholds.require_security_clean and not sec_all:
                bad = [e.run_id for e in entries if not e.security_clean]
                violations.append(f"Security scan failed for benchmark(s): {', '.join(bad)}")

        return EvalLeaderboardReport(
            root_dir=str(root),
            total_benchmarks=total,
            passed_benchmarks=passed,
            overall_resolve_rate_pct=overall_resolve,
            avg_cache_hit_pct=avg_cache,
            total_disallowed_test_edits=total_tamper,
            security_clean_all=sec_all,
            gate_passed=len(violations) == 0,
            gate_violations=violations,
            entries=entries,
        )
