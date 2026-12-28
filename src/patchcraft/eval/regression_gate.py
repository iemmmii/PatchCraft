from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from patchcraft.eval.comparator import RunComparator, RunComparisonReport


class RegressionGatePolicy(BaseModel):
    """Configurable CI regression budget policy comparing a candidate run against a golden baseline."""

    require_resolved: bool = True
    require_security_clean: bool = True
    require_zero_cache_breaks: bool = True
    max_step_delta: int = 2
    max_cost_delta_pct: float = 25.0
    max_kv_cache_drop_pp: float = 5.0
    max_churn_delta: int | None = None


class RegressionViolation(BaseModel):
    rule: str
    expected: str
    actual: str
    severity: Literal["ERROR", "WARN"] = "ERROR"


class RegressionGateReport(BaseModel):
    passed: bool
    policy: RegressionGatePolicy
    comparison: RunComparisonReport
    violations: list[RegressionViolation] = Field(default_factory=list)

    def render_markdown(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"## PatchCraft Trajectory Regression Gate — **{verdict}**",
            self.comparison.render_markdown(),
        ]
        if self.violations:
            lines.extend(
                [
                    "",
                    "### Policy Violations",
                    "| Rule | Expected | Actual | Severity |",
                    "| :--- | :--- | :--- | :---: |",
                ]
            )
            for v in self.violations:
                lines.append(f"| `{v.rule}` | {v.expected} | {v.actual} | `{v.severity}` |")
        else:
            lines.extend(["", "- All regression gate thresholds satisfied (`0` violations)."])
        return "\n".join(lines)


class TrajectoryRegressionGate:
    """Hard policy gate for CI pipelines comparing candidate runs (results.json, CheckpointState,
    PatchCraft JSONL, or CraftRuntime NDJSON event exports) against a golden baseline."""

    def __init__(self, policy: RegressionGatePolicy | None = None) -> None:
        self.policy = policy or RegressionGatePolicy()
        self._comparator = RunComparator()

    def evaluate(
        self,
        baseline_path: Path | str,
        candidate_path: Path | str,
        *,
        baseline_label: str | None = None,
        candidate_label: str | None = None,
    ) -> RegressionGateReport:
        comp = self._comparator.compare(
            baseline_path,
            candidate_path,
            baseline_label=baseline_label,
            candidate_label=candidate_label,
        )
        base = comp.baseline
        cand = comp.candidate
        pol = self.policy
        violations: list[RegressionViolation] = []

        if pol.require_resolved and cand.resolved is False:
            violations.append(
                RegressionViolation(
                    rule="require_resolved",
                    expected="resolved=True",
                    actual="resolved=False",
                )
            )
        if pol.require_security_clean and cand.security_clean is False:
            violations.append(
                RegressionViolation(
                    rule="require_security_clean",
                    expected="security_clean=True",
                    actual="security_clean=False",
                )
            )
        if pol.require_zero_cache_breaks and cand.cache_breaks > 0:
            violations.append(
                RegressionViolation(
                    rule="require_zero_cache_breaks",
                    expected="cache_breaks == 0",
                    actual=f"cache_breaks={cand.cache_breaks}",
                )
            )
        if comp.delta_steps > pol.max_step_delta:
            violations.append(
                RegressionViolation(
                    rule="max_step_delta",
                    expected=f"delta_steps <= +{pol.max_step_delta}",
                    actual=f"{comp.delta_steps:+d} ({base.steps} -> {cand.steps})",
                )
            )
        if base.cost_usd > 0.0 and comp.delta_cost_usd > 0.0:
            pct = round((comp.delta_cost_usd / base.cost_usd) * 100.0, 2)
            if pct > pol.max_cost_delta_pct:
                violations.append(
                    RegressionViolation(
                        rule="max_cost_delta_pct",
                        expected=f"cost increase <= +{pol.max_cost_delta_pct:.1f}%",
                        actual=f"+{pct:.1f}% (${base.cost_usd:.6f} -> ${cand.cost_usd:.6f})",
                    )
                )
        if comp.delta_kv_cache_pp < -abs(pol.max_kv_cache_drop_pp):
            violations.append(
                RegressionViolation(
                    rule="max_kv_cache_drop_pp",
                    expected=f"delta_kv_cache >= -{abs(pol.max_kv_cache_drop_pp):.1f} pp",
                    actual=f"{comp.delta_kv_cache_pp:+.1f} pp ({base.kv_cache_hit_pct:.1f}% -> {cand.kv_cache_hit_pct:.1f}%)",
                )
            )
        if pol.max_churn_delta is not None and comp.delta_churn is not None and comp.delta_churn > pol.max_churn_delta:
            violations.append(
                RegressionViolation(
                    rule="max_churn_delta",
                    expected=f"delta_churn <= +{pol.max_churn_delta}",
                    actual=f"{comp.delta_churn:+d} ({base.churn} -> {cand.churn})",
                )
            )

        return RegressionGateReport(
            passed=len(violations) == 0,
            policy=pol,
            comparison=comp,
            violations=violations,
        )
