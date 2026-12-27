from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from patchcraft.eval.trajectory import TrajectoryAnalyzer


class RunSnapshot(BaseModel):
    label: str
    source_kind: str
    resolved: bool | None = None
    steps: int = 0
    wall_time_sec: float | None = None
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    kv_cache_hit_pct: float = 0.0
    cache_breaks: int = 0
    churn: int | None = None
    security_clean: bool | None = None


class RunComparisonReport(BaseModel):
    baseline: RunSnapshot
    candidate: RunSnapshot
    delta_steps: int = 0
    delta_wall_sec: float | None = None
    delta_cost_usd: float = 0.0
    delta_kv_cache_pp: float = 0.0
    delta_churn: int | None = None
    verdict: Literal["IMPROVED", "REGRESSED", "NEUTRAL"] = "NEUTRAL"
    reasons: list[str] = []

    def render_markdown(self) -> str:
        def _fmt_bool(v: bool | None) -> str:
            return "N/A" if v is None else ("PASS" if v else "FAIL")

        def _fmt_opt(v: float | int | None, suffix: str = "") -> str:
            return "-" if v is None else f"{v}{suffix}"

        lines = [
            f"## PatchCraft A/B Run Comparison: `{self.baseline.label}` vs `{self.candidate.label}` — **{self.verdict}**",
            "",
            "| Metric | Baseline | Candidate | Delta |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Resolved** | `{_fmt_bool(self.baseline.resolved)}` | `{_fmt_bool(self.candidate.resolved)}` | `{'UNCHANGED' if self.baseline.resolved == self.candidate.resolved else ('FIXED' if self.candidate.resolved else 'REGRESSED')}` |",
            f"| **Steps** | `{self.baseline.steps}` | `{self.candidate.steps}` | `{self.delta_steps:+d}` |",
            f"| **Wall Time (s)** | `{_fmt_opt(self.baseline.wall_time_sec, 's')}` | `{_fmt_opt(self.candidate.wall_time_sec, 's')}` | `{f'{self.delta_wall_sec:+.2f}s' if self.delta_wall_sec is not None else '-'}` |",
            f"| **Cost (USD)** | `${self.baseline.cost_usd:.6f}` | `${self.candidate.cost_usd:.6f}` | `{self.delta_cost_usd:+.6f}` |",
            f"| **KV-Cache Hit** | `{self.baseline.kv_cache_hit_pct:.1f}%` | `{self.candidate.kv_cache_hit_pct:.1f}%` | `{self.delta_kv_cache_pp:+.1f} pp` |",
            f"| **Cache Breaks** | `{self.baseline.cache_breaks}` | `{self.candidate.cache_breaks}` | `{self.candidate.cache_breaks - self.baseline.cache_breaks:+d}` |",
            f"| **Diff Churn** | `{_fmt_opt(self.baseline.churn)}` | `{_fmt_opt(self.candidate.churn)}` | `{f'{self.delta_churn:+d}' if self.delta_churn is not None else '-'}` |",
            f"| **Security Scan** | `{_fmt_bool(self.baseline.security_clean)}` | `{_fmt_bool(self.candidate.security_clean)}` | `{'OK' if self.candidate.security_clean is not False else 'ALERT'}` |",
        ]
        if self.reasons:
            lines.extend(["", "**Verdict Rationale**: " + "; ".join(self.reasons)])
        return "\n".join(lines)


class RunComparator:
    """Compares any two PatchCraft eval results.json, CheckpointState, or NDJSON event logs side-by-side."""

    def load_snapshot(self, path: Path | str, *, label: str | None = None) -> RunSnapshot:
        src = Path(path)
        if src.is_dir():
            cand = src / "results.json"
            if cand.is_file():
                src = cand
        if not src.is_file():
            raise FileNotFoundError(f"Run artifact not found: {path}")

        effective_label = label or (src.parent.name if src.name == "results.json" else src.stem)

        if src.suffix.lower() in (".jsonl", ".ndjson"):
            traj = TrajectoryAnalyzer().analyze_file(src)
            return RunSnapshot(
                label=effective_label,
                source_kind="event_log",
                resolved=traj.status in ("COMPLETED", "Submitted"),
                steps=traj.total_steps,
                wall_time_sec=round(traj.wall_duration_sec, 3),
                cost_usd=round(traj.cost_usd, 6),
                prompt_tokens=traj.prompt_tokens,
                cached_tokens=traj.cached_tokens,
                kv_cache_hit_pct=round(traj.overall_cache_hit_pct, 2),
                cache_breaks=len(traj.cache_breaks),
            )

        data: Any = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "checkpoint_id" in data and "messages" in data:
            traj = TrajectoryAnalyzer().analyze_file(src)
            return RunSnapshot(
                label=effective_label,
                source_kind="checkpoint",
                resolved=traj.status in ("COMPLETED", "Submitted"),
                steps=traj.total_steps,
                cost_usd=round(traj.cost_usd, 6),
                prompt_tokens=traj.prompt_tokens,
                cached_tokens=traj.cached_tokens,
                kv_cache_hit_pct=round(traj.overall_cache_hit_pct, 2),
                cache_breaks=len(traj.cache_breaks),
            )

        if isinstance(data, dict):
            ver = data.get("verification") if isinstance(data.get("verification"), dict) else {}
            prof = data.get("trajectory_profile") if isinstance(data.get("trajectory_profile"), dict) else {}
            resolved = ver.get("resolved")
            if resolved is None and data.get("exit_status"):
                resolved = data.get("exit_status") == "Submitted"
            steps = int(prof.get("total_steps") or data.get("steps") or 0)
            wall = data.get("wall_time_sec")
            cost = float(prof.get("cost_usd") or data.get("cost_usd") or 0.0)
            prompt = int(prof.get("prompt_tokens") or 0)
            cached = int(prof.get("cached_tokens") or 0)
            kv = float(prof.get("overall_cache_hit_pct") or (round(cached * 100.0 / prompt, 2) if prompt > 0 else 0.0))
            breaks = len(prof.get("cache_breaks") or [])
            churn = ver.get("total_churn")
            sec = data.get("security_scan_clean")
            return RunSnapshot(
                label=effective_label,
                source_kind="eval_result",
                resolved=bool(resolved) if resolved is not None else None,
                steps=steps,
                wall_time_sec=round(float(wall), 3) if wall is not None else None,
                cost_usd=round(cost, 6),
                prompt_tokens=prompt,
                cached_tokens=cached,
                kv_cache_hit_pct=round(kv, 2),
                cache_breaks=breaks,
                churn=int(churn) if churn is not None else None,
                security_clean=bool(sec) if sec is not None else None,
            )

        raise ValueError(f"Unsupported run artifact JSON format: {src}")

    def compare(
        self,
        baseline_path: Path | str,
        candidate_path: Path | str,
        *,
        baseline_label: str | None = None,
        candidate_label: str | None = None,
    ) -> RunComparisonReport:
        base = self.load_snapshot(baseline_path, label=baseline_label)
        cand = self.load_snapshot(candidate_path, label=candidate_label)

        d_steps = cand.steps - base.steps
        d_wall = (
            round(cand.wall_time_sec - base.wall_time_sec, 3)
            if base.wall_time_sec is not None and cand.wall_time_sec is not None
            else None
        )
        d_cost = round(cand.cost_usd - base.cost_usd, 6)
        d_kv = round(cand.kv_cache_hit_pct - base.kv_cache_hit_pct, 2)
        d_churn = (cand.churn - base.churn) if base.churn is not None and cand.churn is not None else None

        reasons: list[str] = []
        regressed = False
        improved = False

        if base.resolved is True and cand.resolved is False:
            regressed = True
            reasons.append("resolution regressed (PASS -> FAIL)")
        elif base.resolved is False and cand.resolved is True:
            improved = True
            reasons.append("resolution improved (FAIL -> PASS)")

        if base.security_clean is True and cand.security_clean is False:
            regressed = True
            reasons.append("security scan degraded (CLEAN -> ALERT)")
        elif base.security_clean is False and cand.security_clean is True:
            improved = True
            reasons.append("security scan fixed (ALERT -> CLEAN)")

        if not regressed:
            if d_kv <= -10.0:
                regressed = True
                reasons.append(f"KV-Cache hit dropped sharply ({d_kv:+.1f} pp)")
            elif d_kv >= 1.5:
                improved = True
                reasons.append(f"KV-Cache hit improved ({d_kv:+.1f} pp)")

            if base.cost_usd > 0 and d_cost / base.cost_usd > 0.35 and d_steps >= 0:
                regressed = True
                reasons.append(f"cost increased significantly ({d_cost:+.6f} USD)")
            elif base.cost_usd > 0 and d_cost < -0.00001:
                improved = True
                reasons.append(f"cost reduced ({d_cost:+.6f} USD)")

            if d_steps < 0:
                improved = True
                reasons.append(f"fewer steps ({d_steps:+d})")
            if d_churn is not None and d_churn < 0:
                improved = True
                reasons.append(f"smaller diff churn ({d_churn:+d} lines)")

        verdict: Literal["IMPROVED", "REGRESSED", "NEUTRAL"] = (
            "REGRESSED" if regressed else ("IMPROVED" if improved else "NEUTRAL")
        )
        return RunComparisonReport(
            baseline=base,
            candidate=cand,
            delta_steps=d_steps,
            delta_wall_sec=d_wall,
            delta_cost_usd=d_cost,
            delta_kv_cache_pp=d_kv,
            delta_churn=d_churn,
            verdict=verdict,
            reasons=reasons,
        )
